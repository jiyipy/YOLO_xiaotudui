import torch
from torch import nn
from torchvision import transforms

from YOLODataset import YOLODataset


class TuduiModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 20, 5)
        self.pool = nn.AvgPool2d(2, 2)
        self.conv2 = nn.Conv2d(20, 20, 5)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = self.pool(x)
        x = torch.relu(self.conv2(x))
        return x


if __name__ == '__main__':
    model = TuduiModel()
    # 注意：确认路径是 直接包含图片的文件夹（train下的图片，而非train下还有images文件夹）
    dataset = YOLODataset(
        image_folder=r"D:\PycharmProjects\Data\HelmetDataset-Nolabels\images\train",
        label_folder=r"D:\PycharmProjects\Data\HelmetDataset-Nolabels\labels\train",
        transform=transforms.Compose([
            transforms.Resize((512, 512)),  # 调整顺序：先Resize再ToTensor
            transforms.ToTensor()
        ]),
        label_transform=None  # 现在参数有默认值，这行可以省略
    )
    # 先打印数据集长度，确认加载成功
    print(f"数据集加载成功，共 {len(dataset)} 张图片")
    image, target = dataset[0]
    # print(f"图片张量形状：{image.shape}")
    # print(f"标签张量形状：{target.shape}")
    output = model(image)
    # print(output)
    torch.onnx.export(model,image,"tudui.onnx")