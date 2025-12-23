import os
from PIL import Image
from torch.utils.data import Dataset
import torch
from torchvision import transforms


class YOLODataset(Dataset):
    def __init__(self, image_folder, label_folder, transform=None, label_transform=None):
        """
        修复版YOLO数据集类：解决文件夹读取、非图片过滤、空标签问题
        Args:
            image_folder (str): 图片文件夹路径
            label_folder (str): 标签文件夹路径
            transform (callable, optional): 图片变换，默认None
            label_transform (callable, optional): 标签变换，默认None
        """
        self.image_folder = image_folder
        self.label_folder = label_folder
        self.transform = transform
        self.label_transform = label_transform

        # 关键修复1：只保留图片文件，过滤文件夹/非图片
        self.img_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tiff')
        self.img_names = [
            fname for fname in os.listdir(self.image_folder)
            # 确保是文件 + 是图片格式
            if os.path.isfile(os.path.join(self.image_folder, fname))
               and fname.lower().endswith(self.img_extensions)
        ]

        # 检查数据集是否为空
        if len(self.img_names) == 0:
            raise ValueError(f"在 {image_folder} 中未找到任何图片文件！")

    def __len__(self):
        """
        返回数据集中的图片数量。
        :return: 图片数量（int）
        """
        return len(self.img_names)

    def __getitem__(self, index):
        """
        根据索引获取一张图片及其对应的标签。
        :param index: 图片索引（int）
        :return: (image, target)
            image: 经过transform处理后的图片张量。
            target: 经过label_transform处理后的标签张量，形状为[N, 5]，N为目标数。
        功能：
            1. 加载图片和对应标签。
            2. 标签不存在时返回空张量。
            3. 支持图片和标签的自定义变换。
        异常：
            加载失败时抛出RuntimeError。
        """
        try:
            img_name = self.img_names[index]
            img_path = os.path.join(self.image_folder, img_name)

            # 加载图片（仅处理文件，已过滤文件夹）
            image = Image.open(img_path).convert("RGB")

            # 关键修复2：健壮的文件名分割（支持多小数点，如new1.v2.jpg）
            label_name = os.path.splitext(img_name)[0] + ".txt"
            label_path = os.path.join(self.label_folder, label_name)

            target = []
            if os.path.exists(label_path):
                with open(label_path, "r", encoding="utf-8") as f:
                    for line in f.readlines():
                        parts = line.strip().split()
                        if len(parts) == 5:
                            try:
                                class_id, x_center, y_center, width, height = map(float, parts)
                                target.append([class_id, x_center, y_center, width, height])
                            except ValueError:
                                print(f"警告：{label_path} 中该行解析失败，跳过：{line.strip()}")

            # 关键修复3：空标签转为[0,5]张量，避免维度错误
            target = torch.tensor(target) if target else torch.empty((0, 5))

            # 应用变换（调整顺序：先Resize再ToTensor更合理）
            if self.transform is not None:
                image = self.transform(image)

            # 标签变换（如有）
            if self.label_transform is not None:
                target = self.label_transform(target)

            return image, target

        except Exception as e:
            raise RuntimeError(f"加载索引 {index} 失败（图片：{img_path}）：{str(e)}") from e


if __name__ == '__main__':
    # 本地测试用例（替换为你的路径）
    train_dataset = YOLODataset(
        image_folder=r"D:\PycharmProjects\Data\HelmetDataset-Nolabels\images\train",
        label_folder=r"D:\PycharmProjects\Data\HelmetDataset-Nolabels\labels\train",
        transform=transforms.Compose([
            transforms.Resize((512, 512)),  # 先Resize再ToTensor
            transforms.ToTensor()
        ]),
        label_transform=None
    )
    print(f"数据集长度：{len(train_dataset)}")
    img, label = train_dataset[0]
    print(f"图片形状：{img.shape}")
    print(f"标签形状：{label.shape}")