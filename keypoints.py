import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from torch.optim import Adam

from keypoints.data_augments import TpsAndRotate, nop
from keypoints.models import keynet
from keypoints.utils import ResultsLogger
# from apex import amp
from keypoints.ds import datasets as ds
from keypoints.config import config
from keypoints.models.losses import PerceptualLoss
import os
import sys
from torch import nn


if __name__ == '__main__':

    args = config()
    torch.cuda.set_device(args.device)
    run_dir = f'data/models/keypoints/{args.model_type}/run_{args.run_id}'

    """ logging """
    display = ResultsLogger(run_dir=run_dir,
                            num_keypoints=args.model_keypoints,
                            title='Results',
                            visuals=args.display,
                            image_capture_freq=args.display_freq,
                            kp_rows=args.display_kp_rows,
                            comment=args.comment)
    display.header(args)

    """ dataset """
    datapack = ds.datasets[args.dataset]
    train, test = datapack.make(args.dataset_train_len, args.dataset_test_len, data_root=args.data_root)
    pin_memory = False if args.device == 'cpu' else True
    train_l = DataLoader(train, batch_size=(1 if args.debug_single_image else args.batch_size), shuffle=True, drop_last=not args.debug_single_image, pin_memory=pin_memory)
    test_l = DataLoader(test, batch_size=(1 if args.debug_single_image else args.batch_size), shuffle=True, drop_last=not args.debug_single_image, pin_memory=pin_memory)

    """ data augmentation """
    if args.data_aug_type == 'tps_and_rotate':
        augment = TpsAndRotate(args.data_aug_tps_cntl_pts, args.data_aug_tps_variance, args.data_aug_max_rotate)
    else:
        augment = nop

    """ model """
    kp_network = keynet.make(args).to(args.device)
    if torch.cuda.device_count() > 1:
        kp_network = torch.nn.DataParallel(kp_network)

    """ optimizer """
    optim = Adam(kp_network.parameters(), lr=1e-5)

    """ optional debug logging to file """
    if args.debug:
        os.makedirs(run_dir, exist_ok=True)
        log_path = os.path.join(run_dir, 'debug_train.log')
        # tee stdout to file
        class Tee:
            def __init__(self, *files):
                self.files = files
            def write(self, data):
                for f in self.files:
                    f.write(data)
            def flush(self):
                for f in self.files:
                    f.flush()
        logfile = open(log_path, 'a', buffering=1)
        sys.stdout = Tee(sys.stdout, logfile)
        sys.stderr = Tee(sys.stderr, logfile)

    hooks = []
    def _stat_tensor(name, t):
        with torch.no_grad():
            return {
                'name': name,
                'shape': tuple(t.shape),
                'min': float(t.min().item()),
                'max': float(t.max().item()),
                'mean': float(t.mean().item()),
                'std': float(t.std(unbiased=False).item()) if t.numel() > 1 else 0.0
            }

    def _register_activation_hooks(module, prefix=''):
        for name, child in module.named_children():
            full = f"{prefix}.{name}" if prefix else name
            def _make_hook(nm):
                def hook(m, inp, out):
                    try:
                        if isinstance(out, (list, tuple)):
                            outs = out
                        else:
                            outs = [out]
                        for j, o in enumerate(outs):
                            if torch.is_tensor(o):
                                s = _stat_tensor(f"{nm}[{j}]", o)
                                print(f"[ACT] {s}")
                    except Exception as e:
                        print(f"[ACT][ERR] {nm}: {e}")
                return hook
            hooks.append(child.register_forward_hook(_make_hook(full)))
            _register_activation_hooks(child, full)

    if args.debug and args.debug_log_activations:
        _register_activation_hooks(kp_network)

    """ apex mixed precision """
    # if args.device != 'cpu':
    #     model, optimizer = amp.initialize(kp_network, optim, opt_level=args.opt_level)

    """ loss function """
    perceptual_criterion = PerceptualLoss(args.device)
    l2_criterion = nn.MSELoss()

    # Lambda is a weight to balance the two losses. 
    # 1.0 is a good starting point for L2 loss.
    l2_lambda = 0.01

    def hybrid_loss(reconstructed_x, target_x, mask):
        # Apply the mask before calculating losses to ignore augmented areas
        masked_recon = reconstructed_x * mask
        masked_target = target_x * mask

        # Calculate both losses
        perceptual_loss = perceptual_criterion(masked_recon, masked_target)
        l2_loss = l2_criterion(masked_recon, masked_target)

        # Combine them using the lambda weight
        return perceptual_loss + (l2_lambda * l2_loss)

    criterion = hybrid_loss

    def to_device(data, device):
        return tuple([x.to(device) for x in data])

    fixed_train_data = None
    fixed_test_data = None

    for epoch in range(1, args.epochs + 1):

        if not args.demo:
            """ training """
            if args.debug_single_image:
                batch = tqdm(train_l, total=1)
            else:
                batch = tqdm(train_l, total=len(train) // (1 if args.debug_single_image else args.batch_size))
            for i, data in enumerate(batch):
                data = to_device(data, device=args.device)
                if args.debug_single_image:
                    if fixed_train_data is None:
                        fixed_train_data = data
                    else:
                        data = fixed_train_data
                x, x_, loss_mask = augment(*data)

                if args.debug_single_image:
                    # Fix single sample for all iterations
                    x = x[:1]
                    x_ = x_[:1]
                    loss_mask = loss_mask[:1]

                optim.zero_grad()
                x_t, z, k, m, p, heatmap = kp_network(x, x_)

                loss = criterion(x_t, x_, loss_mask)

                if args.debug and (i % args.debug_log_every == 0):
                    print(f"[EPOCH {epoch}][ITER {i}] loss={loss.item():.6f}")
                    # Stats for key tensors
                    for nm, t in [('x', x), ('x_', x_), ('x_t', x_t), ('z', z), ('k', k), ('m', m), ('p', p), ('heatmap', heatmap)]:
                        if torch.is_tensor(t):
                            print(f"[TENSOR] {_stat_tensor(nm, t)}")
                    # Perceptual features
                    if hasattr(criterion, 'last_recon_feats') and criterion.last_recon_feats is not None:
                        for li, (rf, tf) in enumerate(zip(criterion.last_recon_feats, criterion.last_target_feats)):
                            print(f"[PERCEPT][L{li}] recon={_stat_tensor('recon', rf)} target={_stat_tensor('target', tf)}")
                    # Parameter stats
                    if args.debug_log_params:
                        for pname, p in kp_network.named_parameters():
                            print(f"[PARAM] {pname} {_stat_tensor(pname, p)}")

                # if args.device != 'cpu':
                #     with amp.scale_loss(loss, optim) as scaled_loss:
                #         scaled_loss.backward()
                # else:
                loss.backward()
                if args.debug and args.debug_log_params and (i % args.debug_log_every == 0):
                    for pname, p in kp_network.named_parameters():
                        if p.grad is not None:
                            print(f"[GRAD] {pname} {_stat_tensor(pname, p.grad)}")
                optim.step()

                if args.debug_single_image:
                    break

                if i % args.checkpoint_freq == 0:
                    if hasattr(kp_network, 'module'):
                        kp_network.module.save(run_dir + '/checkpoint')
                    else:
                        kp_network.save(run_dir + '/checkpoint')

                display.log(batch, epoch, i, loss, optim, x, x_, x_t, heatmap, k, m, p, loss_mask, type='train', depth=20)

        """ test  """
        with torch.no_grad():
            if args.debug_single_image:
                batch = tqdm(test_l, total=1)
            else:
                batch = tqdm(test_l, total=len(test) // (1 if args.debug_single_image else args.batch_size))
            for i, data in enumerate(batch):
                data = to_device(data, device=args.device)
                if args.debug_single_image:
                    if fixed_test_data is None:
                        fixed_test_data = data
                    else:
                        data = fixed_test_data
                x, x_, loss_mask = augment(*data)

                if args.debug_single_image:
                    x = x[:1]
                    x_ = x_[:1]
                    loss_mask = loss_mask[:1]

                x_t, z, k, m, p, heatmap = kp_network(x, x_)
                loss = criterion(x_t, x_, loss_mask)

                if args.debug and (i % args.debug_log_every == 0):
                    print(f"[TEST][EPOCH {epoch}][ITER {i}] loss={loss.item():.6f}")
                    for nm, t in [('x', x), ('x_', x_), ('x_t', x_t), ('z', z), ('k', k), ('m', m), ('p', p), ('heatmap', heatmap)]:
                        if torch.is_tensor(t):
                            print(f"[TEST][TENSOR] {_stat_tensor(nm, t)}")
                    if hasattr(criterion, 'last_recon_feats') and criterion.last_recon_feats is not None:
                        for li, (rf, tf) in enumerate(zip(criterion.last_recon_feats, criterion.last_target_feats)):
                            print(f"[TEST][PERCEPT][L{li}] recon={_stat_tensor('recon', rf)} target={_stat_tensor('target', tf)}")

                display.log(batch, epoch, i, loss, optim, x, x_, x_t, heatmap, k, m, p, loss_mask, type='test', depth=20)

                if args.debug_single_image:
                    break

            ave_loss, best_loss = display.end_epoch(epoch, optim)

            """ save if model improved """
            if ave_loss <= best_loss and not args.demo:
                if hasattr(kp_network, 'module'):
                    kp_network.module.save(run_dir + '/best')
                else:
                    kp_network.save(run_dir + '/best')

    # Cleanup hooks and log file handles
    for h in hooks:
        try:
            h.remove()
        except Exception:
            pass
