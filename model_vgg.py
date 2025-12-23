import torch
import torchvision
from torch import nn
from torchvision import transforms

from YOLODataset import YOLODataset


class TuduiModel(nn.Module):
    """
    使用预训练的VGG16模型作为特征提取器的神经网络模型。

    Attributes:
        feature_extract (nn.Module): VGG16模型，用于特征提取和分类。

    Methods:
        __init__(): 初始化VGG16模型的特征提取模块
        forward(x): 定义前向传播逻辑。
    """     
    def __init__(self):
        super().__init__()
        self.feature_extract = torchvision.models.vgg16().features

    def forward(self, x):
        return self.feature_extract(x)


if __name__ == '__main__':
    model = TuduiModel()
    print(model)
    input = torch.rand(1, 3, 448, 448)
    output = model(input)
    print(output)
    print(output.shape)
    # # 注意：确认路径是 直接包含图片的文件夹（train下的图片，而非train下还有images文件夹）
    # dataset = YOLODataset(
    #     image_folder=r"D:\PycharmProjects\Data\HelmetDataset-Nolabels\images\train",
    #     label_folder=r"D:\PycharmProjects\Data\HelmetDataset-Nolabels\labels\train",
    #     transform=transforms.Compose([
    #         transforms.Resize((512, 512)),  # 调整顺序：先Resize再ToTensor
    #         transforms.ToTensor()
    #     ]),
    #     label_transform=None  # 现在参数有默认值，这行可以省略
    # )
    # # 先打印数据集长度，确认加载成功
    # print(f"数据集加载成功，共 {len(dataset)} 张图片")
    # image, target = dataset[0]
    # image = image.unsqueeze(0)  # 添加批次维度
    # print(f"图片张量形状：{image.shape}")
    # print(f"标签张量形状：{target.shape}")
    # output = model(image)
    # print(output)
    # torch.onnx.export(model,image,"tudui.onnx")
    # print(model)
