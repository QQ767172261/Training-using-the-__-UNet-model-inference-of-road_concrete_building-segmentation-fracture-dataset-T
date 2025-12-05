使用 **U-Net 模型进行训练、推理 道路/混凝土/建筑物分割裂缝数据集 建筑物类分割裂缝数据集的训练及应用 Crack500 - DeepCrack
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/0ad68530b65549289ce3fed38ec53394.png)

@[toc]
以下文字及代码仅供参考学习。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/6d03e8148ecd44128bbfd9d44ec7e90a.png)


**语义分割任务的道路与混凝土裂缝检测数据集**，：

- Crack500
- DeepCrack
- CFD (Concrete Crack Dataset)
- CrackTree200
- CrackForest

 **1万张图像和标签（mask）**，以下是针对该类数据集使用 **U-Net 模型进行训练、推理、评估及部署的完整流程指南**，涵盖数据预处理、数据增强、模型训练、性能评估等关键步骤。仅供参考学习！

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/48a2c1b463c243279104872434d2c099.png)


---

## 🧾 数据集总览

| 属性 | 说明 |
|------|------|
| 图像数量 | >10,000 张 |
| 图像类型 | RGB 或灰度图（根据具体数据集） |
| 标签格式 | PNG 掩膜（单通道），裂缝为白色（255）或1，背景为黑色（0） |
| 图像尺寸 | 统一为 224x224 像素 |
| 包含内容 | 含裂缝图像 + 不含裂缝图像 |
| 数据增强方式 | 翻转、旋转、亮度变换、裁剪、缩放等 |
| 支持任务 | 道路裂缝检测、混凝土裂缝检测、语义分割 |

---

## 🧱 数据结构建议（适合 PyTorch）

```
crack_dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── masks/
    ├── train/
    ├── val/
    └── test/
```

> ✅ 假设你已将数据组织为上述结构，并划分好训练集、验证集和测试集。

---

## 📝 创建 `data.yaml` 文件（可选）

```yaml
train:
  images: ./crack_dataset/images/train
  masks: ./crack_dataset/masks/train
val:
  images: ./crack_dataset/images/val
  masks: ./crack_dataset/masks/val
test:
  images: ./crack_dataset/images/test
  masks: ./crack_dataset/masks/test

nc: 1
names: ['crack']
```

---

## ⚙️ 环境搭建（PyTorch + 相关库）

```bash
pip install torch torchvision numpy opencv-python scikit-learn albumentations matplotlib tqdm
```

---

## 🧠 分割检测任务模型选择优劣势

| 模型 | 特点 | 推荐理由 |
|------|------|----------|
| **U-Net** | 编码器-解码器结构，跳跃连接 | 小样本效果好，参数少，适合裂缝 |
| **U-Net++ / U-Net3D** | 更复杂的跳跃连接 | 提升精度，但复杂度更高 |
| **DeepLabV3+** | 多尺度空洞卷积 | 对上下文建模更强 |
| **FCN / SegNet** | 结构简单 | 入门友好 |

📌 **推荐模型：U-Net**

- 轻量级，适合小样本
- 容易实现，泛化能力强
- 可以使用预训练编码器（如 ResNet）

---

## 📦 下载 U-Net 示例代码（PyTorch 实现）

### 1. 自定义 Dataset 类（支持数据增强）

```python
import os
from PIL import Image
import numpy as np
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2

class CrackDataset(torch.utils.data.Dataset):
    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.images = os.listdir(image_dir)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.image_dir, img_name)
        mask_path = os.path.join(self.mask_dir, img_name)

        image = np.array(Image.open(img_path).convert("RGB"))
        mask = np.array(Image.open(mask_path).convert("L"), dtype=np.float32)

        # 二值化mask
        mask[mask == 255] = 1.0

        if self.transform:
            augmentations = self.transform(image=image, mask=mask)
            image = augmentations["image"]
            mask = augmentations["mask"]

        return image, mask.unsqueeze(0)  # shape: [C, H, W]
```

---

### 2. 构建 U-Net 模型（简化版）

```python
import torch
import torch.nn as nn

def double_conv(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True)
    )

class UNet(nn.Module):
    def __init__(self, in_channels=3):
        super(UNet, self).__init__()
        
        self.down1 = double_conv(in_channels, 64)
        self.down2 = double_conv(64, 128)
        self.down3 = double_conv(128, 256)
        self.down4 = double_conv(256, 512)

        self.maxpool = nn.MaxPool2d(2)

        self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.up_conv3 = double_conv(512, 256)

        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.up_conv2 = double_conv(256, 128)

        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.up_conv1 = double_conv(128, 64)

        self.final_conv = nn.Conv2d(64, 1, kernel_size=1)

    def forward(self, x):
        # 下采样路径
        conv1 = self.down1(x)
        x = self.maxpool(conv1)

        conv2 = self.down2(x)
        x = self.maxpool(conv2)

        conv3 = self.down3(x)
        x = self.maxpool(conv3)

        x = self.down4(x)

        # 上采样路径
        x = self.up3(x)
        x = torch.cat([x, conv3], dim=1)
        x = self.up_conv3(x)

        x = self.up2(x)
        x = torch.cat([x, conv2], dim=1)
        x = self.up_conv2(x)

        x = self.up1(x)
        x = torch.cat([x, conv1], dim=1)
        x = self.up_conv1(x)

        return torch.sigmoid(self.final_conv(x))
```

---

### 3. 训练脚本

```python
from torch.utils.data import DataLoader
import torch.optim as optim
import torch.nn.functional as F

# 数据增强
transform = A.Compose([
    A.Resize(height=224, width=224),
    A.ToFloat(max_value=255),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    ToTensorV2()
])

# 加载数据
train_dataset = CrackDataset('images/train', 'masks/train', transform=transform)
val_dataset = CrackDataset('images/val', 'masks/val', transform=transform)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16)

# 初始化模型
device = "cuda" if torch.cuda.is_available() else "cpu"
model = UNet().to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-4)
criterion = nn.BCELoss()

# 开始训练
for epoch in range(50):  # 50个epoch
    model.train()
    for images, masks in train_loader:
        images = images.to(device)
        masks = masks.to(device)

        outputs = model(images)
        loss = criterion(outputs, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f"Epoch [{epoch+1}/50], Loss: {loss.item():.4f}")
```

---

### 4. 推理 & 可视化

```python
import matplotlib.pyplot as plt

model.eval()
with torch.no_grad():
    images, masks = next(iter(val_loader))
    outputs = model(images.to(device)).cpu().numpy()

    for i in range(len(outputs)):
        plt.figure(figsize=(10, 5))
        plt.subplot(1, 3, 1)
        plt.title("Image")
        plt.imshow(images[i].permute(1, 2, 0).cpu().numpy())

        plt.subplot(1, 3, 2)
        plt.title("Mask")
        plt.imshow(masks[i][0].cpu().numpy(), cmap='gray')

        plt.subplot(1, 3, 3)
        plt.title("Prediction")
        plt.imshow(outputs[i][0] > 0.5, cmap='gray')

        plt.show()
```

---

## 📊 模型评估指标（语义分割）

```python
from sklearn.metrics import jaccard_score, f1_score

def calculate_metrics(preds, targets):
    preds = preds.flatten()
    targets = targets.flatten()
    iou = jaccard_score(targets, preds)
    dice = f1_score(targets, preds)
    return {"IoU": iou, "Dice": dice}
```

---

## 📦 模型导出（ONNX / TorchScript）

```python
dummy_input = torch.randn(1, 3, 224, 224).to(device)
torch.onnx.export(model, dummy_input, "unet_crack.onnx", export_params=True)
```

---

## 🧪 数据增强 & 预处理脚本（Python）

```python
import os
import cv2
import random
import numpy as np
from pathlib import Path
from tqdm import tqdm

def preprocess_and_augment(src_img_dir, src_mask_dir, dst_img_dir, dst_mask_dir, num_aug=3):
    os.makedirs(dst_img_dir, exist_ok=True)
    os.makedirs(dst_mask_dir, exist_ok=True)

    for img_file in tqdm(os.listdir(src_img_dir)):
        img_path = os.path.join(src_img_dir, img_file)
        mask_path = os.path.join(src_mask_dir, img_file)

        img = cv2.imread(img_path)
        mask = cv2.imread(mask_path, 0)

        # 保存原始
        cv2.imwrite(os.path.join(dst_img_dir, img_file), img)
        cv2.imwrite(os.path.join(dst_mask_dir, img_file), mask)

        # 数据增强
        for i in range(num_aug):
            aug_img, aug_mask = augment_image(img, mask)
            new_name = f"{Path(img_file).stem}_aug_{i}{Path(img_file).suffix}"
            cv2.imwrite(os.path.join(dst_img_dir, new_name), aug_img)
            cv2.imwrite(os.path.join(dst_mask_dir, new_name), aug_mask)

def augment_image(img, mask):
    if random.random() > 0.5:
        img = cv2.flip(img, 1)
        mask = cv2.flip(mask, 1)
    if random.random() > 0.5:
        img = cv2.flip(img, 0)
        mask = cv2.flip(mask, 0)
    if random.random() > 0.5:
        angle = random.choice([90, 180, 270])
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1)
        img = cv2.warpAffine(img, M, (w, h))
        mask = cv2.warpAffine(mask, M, (w, h))
    return img, mask
```

---

## ✅ 小结

 **道路与混凝土裂缝语义分割系统训练与部署方案**，适用于 Crack500、DeepCrack、CFD、CrackTree200、CrackForest 等数据集

---
以下文字及diamond仅供参考学习

