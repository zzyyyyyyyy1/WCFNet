"""WCFIM and Haar wavelet utilities for WCFNet."""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 基础模块：轻量 Conv-BN-Act
# ============================================================
class ConvBNAct(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1, groups=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, groups=groups, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


# ============================================================
# 固定 Haar DWT / IDWT
# 不依赖 pytorch_wavelets，直接可用
# ============================================================
class HaarDWT2D(nn.Module):
    """
    对单通道/多通道输入做 1-level Haar DWT
    输入:  x [B, C, H, W]
    输出:  ll, lh, hl, hh, 每个都是 [B, C, H/2, W/2]
    注意:
    - 若 H/W 为奇数，会先 replicate pad 到偶数
    """
    def __init__(self):
        super().__init__()

        # Haar 2x2 kernel
        ll = torch.tensor([[1., 1.],
                           [1., 1.]]) * 0.5
        lh = torch.tensor([[1., 1.],
                           [-1., -1.]]) * 0.5
        hl = torch.tensor([[1., -1.],
                           [1., -1.]]) * 0.5
        hh = torch.tensor([[1., -1.],
                           [-1., 1.]]) * 0.5

        # [4, 1, 2, 2]
        filt = torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1)
        self.register_buffer('filt', filt)

    def forward(self, x):
        B, C, H, W = x.shape

        pad_h = H % 2
        pad_w = W % 2

        if pad_h != 0 or pad_w != 0:
            # 右边 / 下边 replicate pad 到偶数
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='replicate')

        _, _, H2, W2 = x.shape

        # group conv：每个通道各自做一套 4 个小波滤波器
        weight = self.filt.repeat(C, 1, 1, 1)   # [4*C,1,2,2]
        y = F.conv2d(x, weight, stride=2, padding=0, groups=C)  # [B,4*C,H/2,W/2]

        # 还原成 [B,C,4,H/2,W/2]
        y = y.view(B, C, 4, H2 // 2, W2 // 2)

        ll = y[:, :, 0, :, :]
        lh = y[:, :, 1, :, :]
        hl = y[:, :, 2, :, :]
        hh = y[:, :, 3, :, :]

        return ll, lh, hl, hh, pad_h, pad_w


class HaarIDWT2D(nn.Module):
    """
    对 [B, C, H/2, W/2] 的 ll/lh/hl/hh 做 Haar IDWT
    输出 [B, C, H, W]
    """
    def __init__(self):
        super().__init__()

        ll = torch.tensor([[1., 1.],
                           [1., 1.]]) * 0.5
        lh = torch.tensor([[1., 1.],
                           [-1., -1.]]) * 0.5
        hl = torch.tensor([[1., -1.],
                           [1., -1.]]) * 0.5
        hh = torch.tensor([[1., -1.],
                           [-1., 1.]]) * 0.5

        filt = torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1)  # [4,1,2,2]
        self.register_buffer('filt', filt)

    def forward(self, ll, lh, hl, hh, pad_h=0, pad_w=0):
        B, C, H, W = ll.shape

        # [B,C,4,H,W]
        y = torch.stack([ll, lh, hl, hh], dim=2)
        y = y.view(B, 4 * C, H, W)

        # 每个输出通道由对应 4 个子带反卷积重建
        weight = self.filt.repeat(C, 1, 1, 1)  # [4*C,1,2,2]
        x = F.conv_transpose2d(y, weight, stride=2, padding=0, groups=C)  # [B,C,2H,2W]

        if pad_h != 0:
            x = x[:, :, :-pad_h, :]
        if pad_w != 0:
            x = x[:, :, :, :-pad_w]

        return x


# ============================================================
# 子带级可学习滤波
# 这里不复刻 WCFNet 的复数频域滤波器，而是在子带域做轻量可学习调制
# ============================================================
class SubbandFilter(nn.Module):
    """
    输入 3 通道子带，输出 3 通道子带
    可以理解为“小波子带级可学习滤波器”
    """
    def __init__(self, channels=3, hidden=16):
        super().__init__()
        self.filter = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden, bias=False),
            nn.BatchNorm2d(hidden),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False)
        )

        # 残差比例，避免一开始扰动过强
        self.scale = nn.Parameter(torch.tensor(0.5))

    def forward(self, x):
        # residual style
        return x + self.scale * self.filter(x)


# ============================================================
# Wavelet Difference Frontend
# Wavelet reconstruction path, ending at Eq. (17).
# ============================================================
class LearnableWaveletFilter(nn.Module):
    """
    Wavelet reconstruction branch of WCFIM with optional runtime profiling.

    Runtime stages:
        1. Log mapping
        2. DWT
        3. LL modeling & guidance
        4. Channel-difference filtering
        5. Directional interaction
        6. IDWT
    """
    def __init__(
            self,
            use_ll_guidance=True,
            use_direction_fusion=True,
            use_channel_difference=True,
            profile_runtime=False,
            profile_warmup=50,
            profile_print_interval=100):
        super().__init__()

        self.use_ll_guidance = use_ll_guidance
        self.use_direction_fusion = use_direction_fusion
        self.use_channel_difference = use_channel_difference

        # ============================================================
        # Runtime profiling
        # ============================================================
        self.profile_runtime = profile_runtime
        self.profile_warmup = profile_warmup
        self.profile_print_interval = profile_print_interval

        self._profile_forward_count = 0
        self._profile_valid_count = 0

        self._profile_total_ms = {
            'log': 0.0,
            'dwt': 0.0,
            'll_guidance': 0.0,
            'channel_diff_filter': 0.0,
            'direction_fusion': 0.0,
            'idwt': 0.0,
        }

        self.dwt = HaarDWT2D()
        self.idwt = HaarIDWT2D()

        # 低频上下文分支
        self.ll_filter = SubbandFilter(channels=3, hidden=16)

        # 控制 ll_filter 对原始 LL 的修正幅度
        self.ll_res_scale = nn.Parameter(torch.tensor(0.3))

        # LL -> 高频方向子带
        self.lh_ll_scale = nn.Parameter(torch.tensor(0.30))
        self.hl_ll_scale = nn.Parameter(torch.tensor(0.30))
        self.hh_ll_scale = nn.Parameter(torch.tensor(0.20))

        # 高频差分分支
        self.lh_filter = SubbandFilter(channels=3, hidden=16)
        self.hl_filter = SubbandFilter(channels=3, hidden=16)
        self.hh_filter = SubbandFilter(channels=3, hidden=16)

        # 高频方向交流
        self.dir_fusion = nn.Sequential(
            nn.Conv2d(9, 18, kernel_size=1, bias=False),
            nn.BatchNorm2d(18),
            nn.LeakyReLU(inplace=True),

            nn.Conv2d(18, 9, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(9),
            nn.LeakyReLU(inplace=True),

            nn.Conv2d(9, 9, kernel_size=1, bias=True)
        )

        self.dir_fusion_scale = nn.Parameter(torch.tensor(0.3))

    def _channel_diff(self, a, b, c):
        diff_ab = a - b
        diff_bc = b - c
        diff_ac = a - c
        return torch.cat([diff_ab, diff_bc, diff_ac], dim=1)

    # ============================================================
    # Profiling helper
    # ============================================================
    def _new_event(self):
        return torch.cuda.Event(enable_timing=True)

    def reset_runtime_profile(self):
        self._profile_forward_count = 0
        self._profile_valid_count = 0

        for key in self._profile_total_ms:
            self._profile_total_ms[key] = 0.0

    def print_runtime_profile(self):
        if self._profile_valid_count == 0:
            print('\n[Wavelet branch Runtime] No valid profiling samples yet.')
            return

        avg = {
            key: value / self._profile_valid_count
            for key, value in self._profile_total_ms.items()
        }

        total = sum(avg.values())

        print('\n')
        print('=' * 72)
        print('Wavelet branch Runtime Breakdown')
        print('=' * 72)
        print(
            f'Warm-up forwards : {min(self._profile_forward_count, self.profile_warmup)}'
        )
        print(f'Profiled forwards: {self._profile_valid_count}')
        print('-' * 72)
        print(f'{"Operation":35s} {"Latency (ms)":>15s} {"Share (%)":>15s}')
        print('-' * 72)

        display_names = {
            'log': 'Log mapping',
            'dwt': 'DWT',
            'll_guidance': 'LL modeling & guidance',
            'channel_diff_filter': 'Channel-difference filtering',
            'direction_fusion': 'Directional interaction',
            'idwt': 'IDWT',
        }

        for key in [
            'log',
            'dwt',
            'll_guidance',
            'channel_diff_filter',
            'direction_fusion',
            'idwt'
        ]:
            latency = avg[key]
            percentage = 100.0 * latency / total if total > 0 else 0.0

            print(
                f'{display_names[key]:35s} '
                f'{latency:15.4f} '
                f'{percentage:15.2f}'
            )

        print('-' * 72)
        print(f'{"Total Wavelet branch":35s} {total:15.4f} {100.0:15.2f}')
        print('=' * 72)
        print()

    def forward(self, img):
        B, C, H, W = img.shape
        assert C == 3, 'LearnableWaveletFilter only supports RGB input'

        # ============================================================
        # 是否进行 profiling
        # ============================================================
        do_profile = (
            self.profile_runtime
            and img.is_cuda
            and (not self.training)
        )

        if do_profile:
            # 为六个阶段分别创建 CUDA events
            events = [self._new_event() for _ in range(7)]
            events[0].record()

        # ============================================================
        # 1) Log mapping
        # ============================================================
        x = torch.log(img.clamp(min=1e-6))

        if do_profile:
            events[1].record()

        # RGB split
        r = x[:, 0:1, :, :]
        g = x[:, 1:2, :, :]
        b = x[:, 2:3, :, :]

        # ============================================================
        # 2) DWT
        # ============================================================
        r_ll, r_lh, r_hl, r_hh, pad_h, pad_w = self.dwt(r)
        g_ll, g_lh, g_hl, g_hh, _, _ = self.dwt(g)
        b_ll, b_lh, b_hl, b_hh, _, _ = self.dwt(b)

        if do_profile:
            events[2].record()

        # ============================================================
        # 3) LL modeling & guidance
        # ============================================================
        ll_stack = torch.cat([r_ll, g_ll, b_ll], dim=1)

        ll_enh = self.ll_filter(ll_stack)
        ll_hat = ll_stack + self.ll_res_scale * (ll_enh - ll_stack)

        r_ll_hat = ll_hat[:, 0:1, :, :]
        g_ll_hat = ll_hat[:, 1:2, :, :]
        b_ll_hat = ll_hat[:, 2:3, :, :]

        if self.use_ll_guidance:
            r_lh_fused = r_lh + self.lh_ll_scale * r_ll_hat
            g_lh_fused = g_lh + self.lh_ll_scale * g_ll_hat
            b_lh_fused = b_lh + self.lh_ll_scale * b_ll_hat

            r_hl_fused = r_hl + self.hl_ll_scale * r_ll_hat
            g_hl_fused = g_hl + self.hl_ll_scale * g_ll_hat
            b_hl_fused = b_hl + self.hl_ll_scale * b_ll_hat

            r_hh_fused = r_hh + self.hh_ll_scale * r_ll_hat
            g_hh_fused = g_hh + self.hh_ll_scale * g_ll_hat
            b_hh_fused = b_hh + self.hh_ll_scale * b_ll_hat

        else:
            r_lh_fused, g_lh_fused, b_lh_fused = r_lh, g_lh, b_lh
            r_hl_fused, g_hl_fused, b_hl_fused = r_hl, g_hl, b_hl
            r_hh_fused, g_hh_fused, b_hh_fused = r_hh, g_hh, b_hh

        if do_profile:
            events[3].record()

        # ============================================================
        # 4) Channel-difference filtering
        # ============================================================
        if self.use_channel_difference:
            lh_input = self._channel_diff(
                r_lh_fused,
                g_lh_fused,
                b_lh_fused
            )

            hl_input = self._channel_diff(
                r_hl_fused,
                g_hl_fused,
                b_hl_fused
            )

            hh_input = self._channel_diff(
                r_hh_fused,
                g_hh_fused,
                b_hh_fused
            )

        else:
            lh_input = torch.cat(
                [r_lh_fused, g_lh_fused, b_lh_fused],
                dim=1
            )

            hl_input = torch.cat(
                [r_hl_fused, g_hl_fused, b_hl_fused],
                dim=1
            )

            hh_input = torch.cat(
                [r_hh_fused, g_hh_fused, b_hh_fused],
                dim=1
            )

        lh_hat = self.lh_filter(lh_input)
        hl_hat = self.hl_filter(hl_input)
        hh_hat = self.hh_filter(hh_input)

        if do_profile:
            events[4].record()

        # ============================================================
        # 5) Directional interaction
        # ============================================================
        hf_cat = torch.cat([lh_hat, hl_hat, hh_hat], dim=1)

        if self.use_direction_fusion:
            hf_mix = (
                hf_cat
                + self.dir_fusion_scale * self.dir_fusion(hf_cat)
            )
        else:
            hf_mix = hf_cat

        lh_hat, hl_hat, hh_hat = torch.chunk(
            hf_mix,
            3,
            dim=1
        )

        if do_profile:
            events[5].record()

        # ============================================================
        # 6) IDWT
        # ============================================================
        out_channels = []

        for c_idx in range(3):
            rec_c = self.idwt(
                ll_hat[:, c_idx:c_idx + 1, :, :],
                lh_hat[:, c_idx:c_idx + 1, :, :],
                hl_hat[:, c_idx:c_idx + 1, :, :],
                hh_hat[:, c_idx:c_idx + 1, :, :],
                pad_h=pad_h,
                pad_w=pad_w
            )

            out_channels.append(rec_c)

        feat_wavelet_recon = torch.cat(out_channels, dim=1)

        if do_profile:
            events[6].record()

            # 一次 synchronize 即可
            torch.cuda.synchronize()

            self._profile_forward_count += 1

            # --------------------------------------------------------
            # Warm-up 不计入正式统计
            # --------------------------------------------------------
            if self._profile_forward_count > self.profile_warmup:

                stage_times = {
                    'log': events[0].elapsed_time(events[1]),
                    'dwt': events[1].elapsed_time(events[2]),
                    'll_guidance': events[2].elapsed_time(events[3]),
                    'channel_diff_filter': events[3].elapsed_time(events[4]),
                    'direction_fusion': events[4].elapsed_time(events[5]),
                    'idwt': events[5].elapsed_time(events[6]),
                }

                for key, value in stage_times.items():
                    self._profile_total_ms[key] += value

                self._profile_valid_count += 1

                # 每隔一定数量自动打印
                if (
                    self.profile_print_interval > 0
                    and self._profile_valid_count % self.profile_print_interval == 0
                ):
                    self.print_runtime_profile()

        return feat_wavelet_recon


# ============================================================
# WCFIM includes spatial projection, wavelet reconstruction and grouped fusion.

# ============================================================
class WCFIM(nn.Module):
    """Wavelet-guided Cross-Channel Frequency Interaction Module (Eqs. 3–19)."""
    def __init__(
            self,
            use_ll_guidance=True,
            use_direction_fusion=True,
            use_channel_difference=True,
            profile_runtime=False,
            profile_warmup=50,
            profile_print_interval=100):
        super().__init__()

        self.use_ll_guidance = use_ll_guidance
        self.use_direction_fusion = use_direction_fusion
        self.use_channel_difference = use_channel_difference

        self.profile_runtime = profile_runtime
        self.profile_warmup = profile_warmup
        self.profile_print_interval = profile_print_interval

        self._profile_forward_count = 0
        self._profile_valid_count = 0

        self._profile_total_ms = {
            'spatial': 0.0,
            'wcfim': 0.0,
            'spectral': 0.0,
            'fusion': 0.0,
            'total': 0.0,
        }

        # ============================================================
        # Spatial branch
        # ============================================================
        self.spatial_net = nn.Sequential(
            nn.Conv2d(
                3, 24, 3, 1, 1,
                groups=1,
                bias=False
            ),
            nn.BatchNorm2d(24),
            nn.LeakyReLU(inplace=True),
        )

        # ============================================================
        # Spectral branch
        # ============================================================
        self.spectral_net = nn.Sequential(
            nn.Conv2d(
                3, 24, 3, 1, 1,
                groups=1,
                bias=False
            ),
            nn.BatchNorm2d(24),
            nn.LeakyReLU(inplace=True),
        )

        # ============================================================
        # Fusion
        # ============================================================
        self.fuse_net = nn.Sequential(
            nn.Conv2d(
                48, 32, 3, 1, 1,
                groups=2,
                bias=False
            ),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(inplace=True),

            nn.Conv2d(
                32, 3, 3, 1, 1,
                groups=1,
                bias=True
            )
        )

        # ============================================================
        # Wavelet branch
        # ============================================================
        self.wavelet_front = LearnableWaveletFilter(
            use_ll_guidance=use_ll_guidance,
            use_direction_fusion=use_direction_fusion,
            use_channel_difference=use_channel_difference,
            profile_runtime=profile_runtime,
            profile_warmup=profile_warmup,
            profile_print_interval=profile_print_interval
        )

    def _new_event(self):
        return torch.cuda.Event(enable_timing=True)

    def reset_runtime_profile(self):
        self._profile_forward_count = 0
        self._profile_valid_count = 0

        for key in self._profile_total_ms:
            self._profile_total_ms[key] = 0.0

        self.wavelet_front.reset_runtime_profile()

    def print_runtime_profile(self):
        if self._profile_valid_count == 0:
            print('\n[WCFIM Runtime] No valid profiling samples yet.')
            return

        avg = {
            key: value / self._profile_valid_count
            for key, value in self._profile_total_ms.items()
        }

        print('\n')
        print('=' * 72)
        print('WCFIM Runtime Breakdown')
        print('=' * 72)
        print(f'Profiled forwards: {self._profile_valid_count}')
        print('-' * 72)
        print(f'{"Component":30s} {"Latency (ms)":>18s}')
        print('-' * 72)

        print(f'{"Spatial branch":30s} {avg["spatial"]:18.4f}')
        print(f'{"Wavelet branch":30s} {avg["wcfim"]:18.4f}')
        print(f'{"Spectral branch":30s} {avg["spectral"]:18.4f}')
        print(f'{"Fusion":30s} {avg["fusion"]:18.4f}')

        print('-' * 72)
        print(f'{"Total WCFIM":30s} {avg["total"]:18.4f}')
        print('=' * 72)
        print()

        # 同时打印 Wavelet branch 内部 breakdown
        self.wavelet_front.print_runtime_profile()

    def forward(self, x):

        do_profile = (
            self.profile_runtime
            and x.is_cuda
            and (not self.training)
        )

        if do_profile:
            events = [self._new_event() for _ in range(5)]
            events[0].record()

        # ============================================================
        # 1) Spatial branch
        # ============================================================
        feat_spatial = self.spatial_net(x)

        if do_profile:
            events[1].record()

        # ============================================================
        # 2) Wavelet branch
        # ============================================================
        feat_wavelet_img = self.wavelet_front(x)

        if do_profile:
            events[2].record()

        # ============================================================
        # 3) Spectral branch
        # ============================================================
        feat_wavelet = self.spectral_net(feat_wavelet_img)

        if do_profile:
            events[3].record()

        # ============================================================
        # 4) Fusion
        # ============================================================
        feat_agg = torch.cat(
            [feat_spatial, feat_wavelet],
            dim=1
        )

        x_out = self.fuse_net(feat_agg)

        if do_profile:
            events[4].record()

            torch.cuda.synchronize()

            self._profile_forward_count += 1

            if self._profile_forward_count > self.profile_warmup:

                spatial_ms = events[0].elapsed_time(events[1])
                wcfim_ms = events[1].elapsed_time(events[2])
                spectral_ms = events[2].elapsed_time(events[3])
                fusion_ms = events[3].elapsed_time(events[4])
                total_ms = events[0].elapsed_time(events[4])

                self._profile_total_ms['spatial'] += spatial_ms
                self._profile_total_ms['wcfim'] += wcfim_ms
                self._profile_total_ms['spectral'] += spectral_ms
                self._profile_total_ms['fusion'] += fusion_ms
                self._profile_total_ms['total'] += total_ms

                self._profile_valid_count += 1

                if (
                    self.profile_print_interval > 0
                    and self._profile_valid_count % self.profile_print_interval == 0
                ):
                    self.print_runtime_profile()

        return x_out
