"""
AlphaZero 스타일 Policy Network.

입력 : (B, 17, 19, 19)
출력 : (B, 361) log-probabilities  (index 0~360: 보드 착수 위치)

pass 착수는 UI 버튼으로 처리하므로 모델 출력에서 제외.
데이터셋의 pass 수는 34개(전체의 0.0002%)로 학습 불가 수준.

구조:
  Stem Conv → ResidualBlock × 10 → Policy Head (1×1 conv → Flatten → LogSoftmax)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

BOARD_SIZE   = 19
NUM_CHANNELS = 17   # AlphaZero 입력 채널
NUM_FILTERS  = 128  # ResBlock 필터 수
NUM_BLOCKS   = 10   # ResBlock 반복 수
NUM_ACTIONS  = 361  # 19×19 보드 위치
# NOTE: 데이터셋의 pass 수는 34개(0.0002%)로 학습 불가 수준.
# pass는 UI 버튼으로 처리하고, 모델은 361개 보드 위치만 출력.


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


class PolicyNet(nn.Module):
    """
    Policy Network.

    forward() 반환값: (B, 361) log-probabilities
    학습: NLLLoss
    추론: torch.exp(model(x)) → 확률 분포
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

        # Residual tower
        self.tower = nn.Sequential(
            *[ResidualBlock(filters) for _ in range(num_blocks)]
        )

        # Policy Head - 보드 착수 361개
        self.policy_conv = nn.Conv2d(filters, 1, 1, bias=True)


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, 17, 19, 19)
        반환: (B, 361) log-probabilities
        """
        B = x.size(0)

        x = self.stem(x)
        x = self.tower(x)

        # 보드 착수 브랜치: 1×1 conv → (B, 1, 19, 19) → (B, 361)
        logits = self.policy_conv(x).view(B, BOARD_SIZE * BOARD_SIZE)
        return F.log_softmax(logits, dim=1)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """추론용: (B, 361) 확률 분포 반환."""
        with torch.no_grad():
            return torch.exp(self.forward(x))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = PolicyNet()
    params = count_parameters(model)
    print(f"Parameters: {params:,}  (~{params*4/1024/1024:.1f} MB fp32)")

    dummy = torch.randn(4, NUM_CHANNELS, BOARD_SIZE, BOARD_SIZE)
    out   = model(dummy)
    print(f"Output shape : {out.shape}")
    print(f"Log-prob sum : {torch.exp(out[0]).sum().item():.6f}  (should be ~1.0)")
