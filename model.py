"""
AlphaZero 스타일 Policy + Value Network.

입력 : (B, 17, 19, 19)
출력 :
  policy : (B, 361) log-probabilities  (index 0~360: 보드 착수 위치)
  value  : (B, 1)   tanh 출력 [-1, +1]  (+1 = 현재 플레이어 승)

구조:
  Stem Conv → ResidualBlock × 10 → Policy Head + Value Head (공유 trunk)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

BOARD_SIZE   = 19
NUM_CHANNELS = 17   # AlphaZero 입력 채널
NUM_FILTERS  = 128  # ResBlock 필터 수
NUM_BLOCKS   = 10   # ResBlock 반복 수
NUM_ACTIONS  = 361  # 19×19 보드 위치


class ResidualBlock(nn.Module):
    def __init__(self, filters: int):
        super().__init__()
        self.conv1 = nn.Conv2d(filters, filters, 3, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(filters)
        self.conv2 = nn.Conv2d(filters, filters, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(filters)

    def forward(self, x):
        residual = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return F.relu(x + residual)


class PolicyValueNet(nn.Module):
    """
    Policy + Value Network (AlphaGo Zero 스타일).

    forward() 반환값:
        log_probs : (B, 361) log-probabilities   — Policy 학습: NLLLoss
        value     : (B, 1)   tanh [-1, +1]        — Value  학습: MSELoss
            +1.0 = 현재 플레이어(착수할 색) 승리
            -1.0 = 현재 플레이어 패배

    추론:
        probs = torch.exp(log_probs)        → 착수 확률 분포
        v     = value.squeeze(-1)           → 승률 추정값
    """

    def __init__(
        self,
        in_channels: int = NUM_CHANNELS,
        filters: int = NUM_FILTERS,
        num_blocks: int = NUM_BLOCKS,
    ):
        super().__init__()

        # Stem
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, filters, 3, padding=1, bias=False),
            nn.BatchNorm2d(filters),
            nn.ReLU(inplace=True),
        )

        # Residual tower (공유)
        self.tower = nn.Sequential(
            *[ResidualBlock(filters) for _ in range(num_blocks)]
        )

        # Policy Head: 1×1 conv → (B, 1, 19, 19) → flatten → LogSoftmax
        self.policy_conv = nn.Conv2d(filters, 1, 1, bias=True)

        # Value Head: 1×1 conv → flatten → FC(256) → FC(1) → tanh
        self.value_conv = nn.Conv2d(filters, 1, 1, bias=False)
        self.value_bn   = nn.BatchNorm2d(1)
        self.value_fc1  = nn.Linear(BOARD_SIZE * BOARD_SIZE, 256)
        self.value_fc2  = nn.Linear(256, 1)

    def forward(self, x: torch.Tensor):
        """
        x: (B, 17, 19, 19)
        반환: (log_probs (B, 361), value (B, 1))
        """
        B = x.size(0)

        x = self.stem(x)
        x = self.tower(x)

        # Policy branch
        logits = self.policy_conv(x).view(B, BOARD_SIZE * BOARD_SIZE)
        log_probs = F.log_softmax(logits, dim=1)

        # Value branch
        v = F.relu(self.value_bn(self.value_conv(x))).view(B, BOARD_SIZE * BOARD_SIZE)
        v = F.relu(self.value_fc1(v))
        v = torch.tanh(self.value_fc2(v))  # (B, 1)

        return log_probs, v

    def predict(self, x: torch.Tensor):
        """추론용: (probs (B, 361), value (B, 1)) 반환."""
        with torch.no_grad():
            log_probs, v = self.forward(x)
            return torch.exp(log_probs), v


# 하위 호환성 alias (기존 코드가 PolicyNet을 import하는 경우 대비)
PolicyNet = PolicyValueNet


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = PolicyValueNet()
    params = count_parameters(model)
    print(f"Parameters: {params:,}  (~{params*4/1024/1024:.1f} MB fp32)")

    dummy = torch.randn(4, NUM_CHANNELS, BOARD_SIZE, BOARD_SIZE)
    log_probs, value = model(dummy)
    print(f"Policy output shape : {log_probs.shape}")
    print(f"Value  output shape : {value.shape}")
    print(f"Log-prob sum : {torch.exp(log_probs[0]).sum().item():.6f}  (should be ~1.0)")
    print(f"Value range  : {value.min().item():.3f} ~ {value.max().item():.3f}  (tanh [-1,1])")
