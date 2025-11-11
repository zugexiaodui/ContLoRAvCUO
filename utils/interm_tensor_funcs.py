__all__ = [
    'get_param_id_dict',
    'get_interm_tensor_dict',
    'calc_and_store_solution_components',
    'calc_solution_Theta_bl_t',
    'convert_Theta_bl_t_dict_keys',
    'distribute_solution_Theta_bl_t',
    'set_model_flag',
    'get_head_interm_tensors',
    'calc_and_store_head_solution_components',
    'calc_solution_Theta_h_t',
    'distribute_solution_Theta_h_t',
]

import torch
from torch import nn, Tensor
from torch.utils.data import DataLoader
import torch.nn.functional as F
import torch.utils.hooks
from einops import rearrange
from utils.train_funcs import GlobalVarsManager, set_model_mode
from utils.vit_builder import VisionTransformer, IntermReader
from utils.dataset_builder import define_dataset
from typing import Literal
from collections import OrderedDict
from loguru import logger
from time import time as ttime
from torch.utils.data import Sampler

class UniformSubsetSampler(Sampler):
    def __init__(self, data_source, num_samples):
        self.data_source = data_source
        self.num_samples = num_samples
        dataset_len = len(data_source)
        if num_samples >= dataset_len:
            self.indices = list(range(dataset_len))
        else:
            step = dataset_len / num_samples
            self.indices = [int(i * step) for i in range(num_samples)]

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)


def get_param_id_dict(GVM: GlobalVarsManager, model: VisionTransformer, patterns: list[str]) -> dict[int, dict[Literal['name', 'shape'], str | list[int]]]:
    logger.info(f"Get param id dict with patterns: {patterns}")
    _func_start = ttime()
    if isinstance(patterns, str):
        patterns = [patterns]
    assert isinstance(patterns, list), f"{patterns} is not a list"
    param_id_dict = {}
    for n, p in model.named_parameters():
        if any([_s in n for _s in patterns]):
            param_id_dict[id(p)] = {'name': n, 'shape': list(p.shape)}
    assert len(param_id_dict) > 0, f"{param_id_dict}"

    _valid_block_idxs = list(range(GVM.args.lora_start_block, GVM.args.lora_end_block + 1))
    for _pid in list(param_id_dict.keys()):
        _info_dict = param_id_dict[_pid]
        if _info_dict['name'].startswith('blocks.'):
            _block_idx = int(_info_dict['name'].split('.')[1])
            if _block_idx not in _valid_block_idxs:
                _ret = param_id_dict.pop(_pid)
                assert _ret == _info_dict
                continue
    assert len(param_id_dict) == (GVM.args.lora_end_block + 1 - GVM.args.lora_start_block), f"{len(param_id_dict)} != {GVM.args.lora_end_block + 1 - GVM.args.lora_start_block}"

    logger.info(f"Get param id dict with patterns done, time: {ttime() - _func_start:.2f}s")
    return param_id_dict


def get_interm_tensor_dict(GVM: GlobalVarsManager, model: VisionTransformer, dst_param_id_dict: dict[int, dict[Literal['name', 'shape'], str | list[int]]]) -> dict[int, dict[str, Tensor]]:
    logger.info(f"Get interm tensor dict with dst_param_id_dict: {dst_param_id_dict}")
    _func_start = ttime()

    interm_tensor_dict: dict[int, dict[str, list | Tensor]] = OrderedDict()
    num_tokens = model.embed_len
    embed_dim = model.embed_dim

    def _forward_hook(module: nn.Module, args: tuple[Tensor], output: Tensor):
        if isinstance(module, IntermReader):
            _pid = module.dst_param_id
            _mname = module.module_name
            _interm_tensor: Tensor = args[0]

            if _mname in ('interm_reader_xi'):
                # [B, N, D]
                assert _interm_tensor.shape[1] == num_tokens and _interm_tensor.shape[2] == dst_param_id_dict[_pid]['shape'][-1], f"{_interm_tensor.shape} ; {dst_param_id_dict[_pid]['shape']}"
                assert dst_param_id_dict[_pid]['shape'][-1] == embed_dim, f"{_interm_tensor.shape}"
                _interm_tensor = rearrange(_interm_tensor, 'b n d -> (b n) d')  # [B*N, D]'
            elif _mname == 'interm_reader_yi':
                # [B, N, C=3D]
                assert _interm_tensor.shape[1] == num_tokens and _interm_tensor.shape[2] == dst_param_id_dict[_pid]['shape'][0], f"{_interm_tensor.shape} ; {dst_param_id_dict[_pid]['shape']}"
                assert dst_param_id_dict[_pid]['shape'][0] == embed_dim * 3, f"{_interm_tensor.shape}"
                _interm_tensor = rearrange(_interm_tensor, 'b n c -> (b n) c')  # [B*N, C=3D]
            elif _mname == 'interm_reader_w':
                assert list(_interm_tensor.shape) == dst_param_id_dict[_pid]['shape'], f"{_interm_tensor.shape} ; {dst_param_id_dict[_pid]['shape']}"
                _interm_tensor = rearrange(_interm_tensor, 'c d -> d c')  # [D, C=3D]
            else:
                raise NotImplementedError(_mname)

            if _pid not in interm_tensor_dict:
                interm_tensor_dict[_pid] = {}

            if _mname in ('interm_reader_xi', 'interm_reader_yi'):
                if _mname not in interm_tensor_dict[_pid]:
                    interm_tensor_dict[_pid][_mname] = []
                interm_tensor_dict[_pid][_mname].append(_interm_tensor.cpu())
            elif _mname == 'interm_reader_w':
                if _mname not in interm_tensor_dict[_pid]:
                    interm_tensor_dict[_pid][_mname] = _interm_tensor.cpu()
            else:
                raise NotImplementedError()
        else:
            raise NotImplementedError()

    _handle_list: list[torch.utils.hooks.RemovableHandle] = []
    for n, m in model.named_modules():
        if 'interm_reader' in n and isinstance(m, IntermReader):
            _handle_list.append(m.register_forward_hook(_forward_hook))

    model = set_model_mode(GVM, model, training=False)
    torch.cuda.empty_cache()

    args = GVM.args
    dataset = define_dataset(GVM, GVM.cl_mngr.current_task_classes, training=True, transform_type=args.transform_type, target_map_to_local=args.seperate_head, use_eval_transform=True, expand_times=1)

    sampler = UniformSubsetSampler(dataset, num_samples=min(args.eval_batch_size * args.theta_bl_batches, len(dataset)))
    dataloader = DataLoader(dataset, batch_size=args.eval_batch_size, sampler=sampler, num_workers=args.eval_workers, pin_memory=True, timeout=args.timeout if args.eval_workers > 0 else 0)

    for img, _ in dataloader:
        with torch.no_grad():
            img: Tensor
            model(img.cuda(non_blocking=True))
    torch.cuda.empty_cache()

    for _h in _handle_list:
        _h.remove()

    assert len(interm_tensor_dict) > 0
    assert sorted(list(interm_tensor_dict.keys())) == sorted(list(dst_param_id_dict.keys())), f"!! ({len(interm_tensor_dict.keys())}){interm_tensor_dict.keys()} \n != ({len(dst_param_id_dict.keys())}) {dst_param_id_dict}"

    for _pid, _mname_dict in interm_tensor_dict.items():
        for _mname, _interm_tensor_list in _mname_dict.items():
            if _mname in ('interm_reader_xi', 'interm_reader_yi'):
                interm_tensor_dict[_pid][_mname] = torch.cat(_interm_tensor_list, dim=0)  # [B*N, C|D]
                assert interm_tensor_dict[_pid][_mname].shape[1] in list(dst_param_id_dict[_pid]['shape']), f"{interm_tensor_dict[_pid][_mname].shape} ; {dst_param_id_dict[_pid]['shape']} ; {dst_param_id_dict[_pid]['name']}"
            elif _mname == 'interm_reader_w':
                assert interm_tensor_dict[_pid][_mname].T.shape == tuple(dst_param_id_dict[_pid]['shape']), f"{interm_tensor_dict[_pid][_mname].shape} ; {dst_param_id_dict[_pid]['shape']} ; {dst_param_id_dict[_pid]['name']}"
            else:
                raise NotImplementedError()

    if (_k := 'interm_sample_list') not in GVM.cache_dict:
        GVM.cache_dict[_k] = []
    GVM.cache_dict[_k].append(len(dataset))

    logger.info(f"Get interm tensor dict done ({len(sampler)} samples), time: {ttime() - _func_start:.2f}s")
    return interm_tensor_dict


def calc_and_store_solution_components(GVM: GlobalVarsManager, interm_tensor_dict: dict[int, dict[str, Tensor]], dst_param_id_dict: dict[int, dict[Literal['name', 'shape'], str | list[int]]], idevice: str = 'cpu', idtype=torch.float32):
    logger.info(f"Calc and store solution components")
    _func_start = ttime()
    DEVICE = torch.device(idevice)

    solu_comp_dict_i: dict[int, dict[str, Tensor]] = OrderedDict()
    for _pid, _mname_dict in interm_tensor_dict.items():
        if sorted(list(_mname_dict.keys())) == sorted(['interm_reader_xi', 'interm_reader_yi', 'interm_reader_w']):
            Xi: Tensor = _mname_dict['interm_reader_xi'].to(device=DEVICE, dtype=idtype)  # [N, D]
            Yi: Tensor = _mname_dict['interm_reader_yi'].to(device=DEVICE, dtype=idtype)  # [N, C]
            W0: Tensor = _mname_dict['interm_reader_w'].to(device=DEVICE, dtype=idtype)  # [D, C]
            assert Xi.device == Yi.device == W0.device, f"{Xi.device} != {Yi.device} != {W0.device}"
            assert Xi.dtype == Yi.dtype == W0.dtype, f"{Xi.dtype} != {Yi.dtype} != {W0.dtype}"
            Fi = Xi.T @ Xi  # [D, D]
            Ri = Yi - Xi @ W0  # [N, C] - [N, D] @ [D, C] = [N, C]
            Gi = Xi.T @ Ri  # [D, N] @ [N, C] = [D, C]
            assert Fi.shape[0] == Fi.shape[1] == W0.shape[0], f"{Fi.shape}; {W0.shape}"
            assert Gi.shape[0] == W0.shape[0] and Gi.shape[1] == W0.shape[1], f"{Gi.shape}; {W0.shape}"

            solu_comp_dict_i[_pid] = {'Fi': Fi.cpu().float(), 'Gi': Gi.cpu().float(), 'W0': W0.cpu().float()}
        else:
            raise NotImplementedError(f"Unexpected interm tensor dict keys: {_mname_dict.keys()}")
    assert len(solu_comp_dict_i) == (_l :=  (GVM.args.lora_end_block + 1 - GVM.args.lora_start_block)), f"{len(solu_comp_dict_i)} != {_l}; {len(interm_tensor_dict)}"

    if 'Theta_bl_t-cums' not in GVM.cache_dict:
        GVM.cache_dict['Theta_bl_t-cums'] = OrderedDict()
        for _pid, _str_tensor_dict in solu_comp_dict_i.items():
            GVM.cache_dict['Theta_bl_t-cums'][_pid] = {}
            GVM.cache_dict['Theta_bl_t-cums'][_pid]['Ft'] = _str_tensor_dict['Fi'].cpu().float()
            GVM.cache_dict['Theta_bl_t-cums'][_pid]['Gt'] = _str_tensor_dict['Gi'].cpu().float()
            GVM.cache_dict['Theta_bl_t-cums'][_pid]['W0'] = _str_tensor_dict['W0'].cpu().float()
    else:
        assert GVM.cl_mngr.current_taskid > 0, f"{GVM.cl_mngr.current_taskid}"
        for _pid, _str_tensor_dict in solu_comp_dict_i.items():
            GVM.cache_dict['Theta_bl_t-cums'][_pid]['Ft'] += _str_tensor_dict['Fi'].cpu().float()
            GVM.cache_dict['Theta_bl_t-cums'][_pid]['Gt'] += _str_tensor_dict['Gi'].cpu().float()
            assert torch.all(GVM.cache_dict['Theta_bl_t-cums'][_pid]['W0'] == _str_tensor_dict['W0'])
    for _pid, _mname_dict in list(interm_tensor_dict.items()):
        for _mname in ['interm_reader_xi', 'interm_reader_yi', 'interm_reader_w']:
            if _mname in _mname_dict:
                del interm_tensor_dict[_pid][_mname]
    logger.info(f"Calc and store solution components done, time: {ttime() - _func_start:.2f}s")


def calc_solution_Theta_bl_t(GVM: GlobalVarsManager, eps: float = 1e-5) -> OrderedDict[int, Tensor]:
    logger.info(f"Calc solution Theta_bl_t")
    _func_start = ttime()

    if 'Theta_bl_t-cums' not in GVM.cache_dict:
        raise NotImplementedError("!!")
    solu_comp_dict: dict[int, dict[str, Tensor]] = GVM.cache_dict['Theta_bl_t-cums']

    Theta_bl_t_dict: OrderedDict[int, Tensor] = OrderedDict()
    for _pid, _str_tensor_dict in solu_comp_dict.items():
        Ft: Tensor = _str_tensor_dict['Ft']  # [D, D]
        Gt: Tensor = _str_tensor_dict['Gt']  # [D, C]

        assert Ft.device == Gt.device == torch.device('cpu'), f"{Ft.device} != {Gt.device} != {torch.device('cpu')}"
        assert Ft.dtype == Gt.dtype == torch.float32, f"{Ft.dtype} != {Gt.dtype} != {torch.float32}"

        Ft_inv: Tensor = torch.linalg.inv(torch.eye(Ft.shape[0], device=Ft.device, dtype=torch.float64) * eps + Ft.to(torch.float64))  # [D, D]
        Gt = Gt.to(torch.float64)
        Theta_bl_t: Tensor = Ft_inv @ Gt  # [D, D] @ [D, C] = [D, C]
        assert Theta_bl_t.shape == _str_tensor_dict['W0'].shape, f"{Theta_bl_t.shape} != {_str_tensor_dict['W0'].shape}"
        Theta_bl_t_dict[_pid] = Theta_bl_t  # [D, C]

    logger.info(f"Calc solution Theta_bl_t done, time: {ttime() - _func_start:.2f}s")
    return Theta_bl_t_dict


def _find_buffer_with_pid(_pid: int, _name, model: VisionTransformer, level: int = 2, verbose: bool = False) -> str:
    for n, p in model.named_parameters():
        if id(p) == _pid:
            assert '.' in n
            parent_module_name = n.rsplit('.', level)[0]
            if verbose:
                logger.info(f"parent_module_name: {parent_module_name}")
            for buf_name, _ in model.named_buffers():
                if buf_name == parent_module_name + '.' + _name:
                    if verbose:
                        logger.info(f"Found buffer: {buf_name} for parameter {n} (pid={_pid})")
                    return buf_name
            raise NotImplementedError(f"No buffer found in the same module as parameter {n} (pid={_pid})")
    raise NotImplementedError(f"Parameter with id {_pid} not found")


def _find_param_with_pid(_pid: int, _name, model: VisionTransformer) -> str:
    for n, p in model.named_parameters():
        if id(p) == _pid:
            assert '.' in n, n
            parent_module_name = n.rsplit('.', 2)[0]

            for _param_name, _ in model.named_parameters():
                if _param_name.startswith(parent_module_name + '.') and _param_name.endswith(_name):
                    return _param_name
            raise NotImplementedError(f"No buffer found in the same module as parameter {n} (pid={_pid})")
    raise NotImplementedError(f"Parameter with id {_pid} not found")


def _find_module_with_pid(_pid: int, model: VisionTransformer, verbose: bool = False) -> nn.Module:
    for n, p in model.named_parameters():
        if id(p) == _pid:
            assert '.' in n, n
            parent_module_name = n.rsplit('.', 2)[0]
            if verbose:
                logger.info(f"parent_module_name: {parent_module_name}")
            return model.get_submodule(parent_module_name)
    raise NotImplementedError(f"Parameter with id {_pid} not found")


def _compare_if_same_block(_pid1: int, _pid2: int, model: VisionTransformer, verbose: bool = False) -> bool:
    assert _pid1 != _pid2, f"Comparing the same pid: {_pid1} == {_pid2}"
    param1_name = _find_param_with_pid(_pid1, '', model)
    param2_name = _find_param_with_pid(_pid2, '', model)

    block1_idx = int(param1_name.split('.')[1])
    block2_idx = int(param2_name.split('.')[1])
    if verbose:
        logger.info(f"Comparing blocks: {block1_idx} and {block2_idx} for pids {_pid1} and {_pid2}")
    return block1_idx == block2_idx


def _find_another_pid_within_same_block(inp_pid: int, dict_keys_list: list[int], model: VisionTransformer) -> int:
    _dst_pid_list = []
    for _dst_pid in dict_keys_list:
        if _dst_pid != inp_pid and _compare_if_same_block(inp_pid, _dst_pid, model):
            _dst_pid_list.append(_dst_pid)
    assert len(_dst_pid_list) == 1, f"Expected one K parameter in the same block, found: {_dst_pid_list}"
    return _dst_pid_list[0]


def convert_Theta_bl_t_dict_keys(GVM: GlobalVarsManager, model: VisionTransformer, Theta_bl_t_dict: OrderedDict[int, Tensor]) -> OrderedDict[str, Tensor]:
    logger.info(f"Convert Theta_bl_t_dict keys")

    new_Theta_bl_t_dict: OrderedDict[str, Tensor] = OrderedDict()
    for _pid, Theta_bl_t in Theta_bl_t_dict.items():
        buffer_name = _find_buffer_with_pid(_pid, 'Theta_bl_t', model)
        buffer_tensor: Tensor = model.get_buffer(buffer_name)
        assert buffer_tensor.shape == Theta_bl_t.shape, f"{buffer_tensor.shape} != {Theta_bl_t.shape}"
        new_Theta_bl_t_dict[buffer_name] = Theta_bl_t
    assert len(new_Theta_bl_t_dict) == len(Theta_bl_t_dict), f"{len(new_Theta_bl_t_dict)} != {len(Theta_bl_t_dict)}"
    logger.info(f"Convert Theta_bl_t_dict keys done, {len(new_Theta_bl_t_dict)} keys")

    return new_Theta_bl_t_dict


def distribute_solution_Theta_bl_t(GVM: GlobalVarsManager, model: VisionTransformer, Theta_bl_t_dict: OrderedDict[str, Tensor]):
    logger.info(f"Distribute solution Theta_bl_t")
    _func_start = ttime()

    for _key, Theta_bl_t in Theta_bl_t_dict.items():
        buffer_name = _key
        buffer_tensor: Tensor = model.get_buffer(buffer_name)
        assert buffer_tensor.shape == Theta_bl_t.shape, f"{buffer_tensor.shape} != {Theta_bl_t.shape}"
        buffer_tensor.copy_(Theta_bl_t.to(device=buffer_tensor.device, dtype=buffer_tensor.dtype))  # 将Theta_bl_t分配到对应的Buffer中

    logger.info(f"Distribute solution {Theta_bl_t_dict.keys()} done, time: {ttime() - _func_start:.2f}s")
    return model


def set_model_flag(model: VisionTransformer, flag: Literal['use_Theta_bl_t_for_infer',], value: bool, verbose: bool = True):
    for n, m in model.named_modules():
        if hasattr(m, flag):
            setattr(m, flag, value)
            if verbose:
                logger.info(f"Set {flag} to {value} for {n}")


def get_head_interm_tensors(GVM: GlobalVarsManager, model: VisionTransformer, verbose: bool = True) -> dict[str, Tensor]:
    args = GVM.args
    logger.info(f"Running the forward process.")
    _func_start = ttime()

    model = set_model_mode(GVM, model, training=False)
    torch.cuda.empty_cache()

    dataset = define_dataset(GVM, GVM.cl_mngr.current_task_classes, training=True, transform_type=args.transform_type, target_map_to_local=args.seperate_head, use_eval_transform=True, expand_times=1)
    sampler = UniformSubsetSampler(dataset, num_samples=min(args.eval_batch_size * args.theta_h_batches, len(dataset)))
    dataloader = DataLoader(dataset, batch_size=args.eval_batch_size, sampler=sampler, num_workers=args.eval_workers, pin_memory=True, timeout=args.timeout if args.eval_workers > 0 else 0)

    embed_dim = model.embed_dim
    feats = torch.empty([len(sampler), embed_dim], dtype=torch.float32)
    logits = torch.empty([len(sampler), len(GVM.cl_mngr.current_task_classes)], dtype=torch.float32)
    labels = torch.empty([len(sampler)], dtype=torch.long)

    head_w = model.get_parameter('head.weight').detach().T.cpu()  # [D, C]
    head_b = model.get_parameter('head.bias').detach().cpu()  # [C]

    smp_idx = 0
    for img, lbl in dataloader:
        img: Tensor
        with torch.no_grad():
            _feat = model.encode_image(img.cuda(non_blocking=True), pre_logits=True)  # [B, D]
            _lgts: Tensor = model.head(_feat).cpu()  # [B, C]
        _feat = _feat.cpu()  # [B, D]
        _b = _feat.shape[0]
        feats[smp_idx:smp_idx + _b] = _feat
        logits[smp_idx:smp_idx + _b] = _lgts
        labels[smp_idx:smp_idx + _b] = lbl.cpu()
        smp_idx += _b
    assert smp_idx == len(sampler), f"{smp_idx} != {len(sampler)}"

    head_tensor_dict: dict[str, Tensor] = OrderedDict()
    head_tensor_dict['head_w'] = head_w  # [D, C]
    head_tensor_dict['feats'] = feats  # [N, D]
    head_tensor_dict['logits'] = logits  # [N, C]
    head_tensor_dict['labels'] = labels  # [N]

    logger.info(f"Running the forward process done ({len(sampler)} samples), time: {ttime() - _func_start:.2f}s")
    return head_tensor_dict


def calc_and_store_head_solution_components(GVM: GlobalVarsManager, head_tensor_dict: dict[str, Tensor], idevice: str = 'cpu', idtype=torch.float32):
    logger.info(f"Calc head solution components")
    args = GVM.args
    _func_start = ttime()
    DEVICE = torch.device(idevice)

    Wi: Tensor = head_tensor_dict['head_w']  # [D, C]
    Xi: Tensor = head_tensor_dict['feats'].to(device=DEVICE, dtype=idtype)  # [N, D]
    Li: Tensor = head_tensor_dict['labels'].to(device=DEVICE, dtype=torch.long)  # [N]

    _all_head_w_list: list[Tensor] = []
    _all_head_b_list: list[Tensor] = []
    logger.info(f"GVM.param_dict.keys(): {GVM.param_dict.keys()}")
    for _t in range(GVM.cl_mngr.current_taskid + 1):
        _all_head_w_list.append(GVM.param_dict[f'task_params_{_t}']['head.weight'].detach().T.to(device=DEVICE, dtype=idtype))
        _all_head_b_list.append(GVM.param_dict[f'task_params_{_t}']['head.bias'].detach().T.to(device=DEVICE, dtype=idtype))
    assert torch.all(_all_head_w_list[-1] == Wi), f"Head weight mismatch: {torch.all(_all_head_w_list[-1] == Wi)}"
    Zij = [Xi @ _wj + _bj for _wj, _bj in zip(_all_head_w_list, _all_head_b_list)]

    for _zij in Zij[:-1]:
        _zij.copy_(torch.zeros_like(_zij) + _zij * args.theta_h_alpha)
    Zij[-1].copy_(F.one_hot(Li, num_classes=len(GVM.cl_mngr.current_task_classes)).float() * args.theta_h_beta)

    Pij = [Xi.T @ _zij for _zij in Zij]
    cov_Xi = Xi.T @ Xi  # [D, D]

    if GVM.cl_mngr.current_taskid > 0:
        _sum_Zij_i_lt_j = torch.empty_like(Pij[-1]).copy_(GVM.cache_dict['Theta_h_t-cums']['Ft'] @ Wi * args.theta_h_alpha)

    if 'Theta_h_t-cums' not in GVM.cache_dict:
        GVM.cache_dict['Theta_h_t-cums'] = {}
        GVM.cache_dict['Theta_h_t-cums']['Ft'] = cov_Xi.cpu().float()
        GVM.cache_dict['Theta_h_t-cums']['Wt'] = [Wi.cpu().float()]
        GVM.cache_dict['Theta_h_t-cums']['Pt'] = Pij  # [D, C]
    else:
        GVM.cache_dict['Theta_h_t-cums']['Ft'] += cov_Xi.cpu().float()  # [D, D]
        GVM.cache_dict['Theta_h_t-cums']['Wt'].append(Wi.cpu().float())  # [D, C]
        assert len(GVM.cache_dict['Theta_h_t-cums']['Pt']) == len(Pij) - 1
        for _Pt, _pij in zip(GVM.cache_dict['Theta_h_t-cums']['Pt'], Pij[:-1]):
            _Pt += _pij.cpu().float()  # [D, C]
        GVM.cache_dict['Theta_h_t-cums']['Pt'].append(_sum_Zij_i_lt_j + Pij[-1])  # [D, C]
        assert len(GVM.cache_dict['Theta_h_t-cums']['Pt']) == GVM.cl_mngr.current_taskid + 1, f"{len(GVM.cache_dict['Theta_h_t-cums']['Pt'])} != {GVM.cl_mngr.current_taskid + 1}"

    head_tensor_dict.pop('labels', None)
    head_tensor_dict.pop('logits', None)
    head_tensor_dict.pop('feats', None)

    logger.info(f"Calc head solution components done, time: {ttime() - _func_start:.2f}s")


def calc_solution_Theta_h_t(GVM: GlobalVarsManager, eps: float = 1e-5, idevice: str = 'cpu', idtype=torch.float32) -> Tensor:
    logger.info(f"Calc solution H")
    _func_start = ttime()
    DEVICE = torch.device(idevice)

    if 'Theta_h_t-cums' not in GVM.cache_dict:
        raise NotImplementedError("!!")
    head_solu_comp_dict: dict[str, Tensor] = GVM.cache_dict['Theta_h_t-cums']

    Ft: Tensor = head_solu_comp_dict['Ft'].to(device=DEVICE, dtype=idtype)  # [D, D]
    Wt: list[Tensor] = head_solu_comp_dict['Wt']  # [D, C]*T
    Qt: Tensor = torch.cat([Ft @ _Wti.to(device=DEVICE, dtype=idtype) for _Wti in Wt], dim=1)  # [D, C*T]
    Pt: Tensor = torch.cat(head_solu_comp_dict['Pt'], dim=1).to(device=DEVICE, dtype=idtype)  # [D, C*T]

    assert Qt.shape[1] == Pt.shape[1] == len(GVM.cl_mngr.sofar_task_classes), f"{Qt.shape[1]} != {Pt.shape[1]} != {len(GVM.cl_mngr.sofar_task_classes)}"
    assert Ft.device == Qt.device == Pt.device, f"{Ft.device} != {Qt.device} != {Pt.device}"

    inv_Ft: Tensor = torch.linalg.inv(torch.eye(Ft.shape[0], device=Ft.device, dtype=torch.float64) * eps + Ft.to(torch.float64))  # [D, D]
    Theta_h_t = inv_Ft @ (Pt.to(torch.float64) - Qt.to(torch.float64))
    Theta_h_t = Theta_h_t.to(dtype=torch.float32, device='cpu')  # [D, C*T]
    GVM.cache_dict['Theta_h_t'] = Theta_h_t
    logger.info(f"Calc solution Theta_h_t done, time: {ttime() - _func_start:.2f}s")
    return Theta_h_t


def distribute_solution_Theta_h_t(GVM: GlobalVarsManager, model: VisionTransformer, Theta_h_t: Tensor):
    logger.info(f"Distribute solution Theta_h_t")
    _func_start = ttime()

    model.register_buffer('Theta_h_t', Theta_h_t.T, persistent=False)  # [D, C*T] -> [C*T, D]

    logger.info(f"Distribute solution Theta_h_t done, time: {ttime() - _func_start:.2f}s")
    return model
