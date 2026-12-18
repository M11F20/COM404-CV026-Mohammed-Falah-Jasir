## Main table (raw descriptors, test queries; bold = best per column)

| Descriptor | Dim | Cosine P@5 | Cosine mAP | Euclid. P@5 | Euclid. mAP |
|---|---|---|---|---|---|
| ResNet-50 (CNN) | 2048 | **0.980** | **0.964** | **0.983** | **0.908** |
| HSV colour hist. | 512 | 0.156 | 0.092 | 0.156 | 0.092 |
| HOG | 1764 | 0.104 | 0.078 | 0.104 | 0.078 |
| Colour + HOG | 2276 | 0.145 | 0.093 | 0.145 | 0.093 |

## PCA and PCA whitening: mAP (P@5) [chosen d]

| Descriptor | Distance | Raw | PCA | PCA-whiten |
|---|---|---|---|---|
| ResNet-50 (CNN) | cosine | 0.964 (0.980) | 0.987 (0.992) [d=16] | 0.979 (0.991) [d=16] |
| ResNet-50 (CNN) | euclidean | 0.908 (0.983) | 0.982 (0.992) [d=16] | 0.966 (0.991) [d=16] |
| HSV colour hist. | cosine | 0.092 (0.156) | 0.097 (0.154) [d=32] | 0.091 (0.131) [d=16] |
| HSV colour hist. | euclidean | 0.092 (0.156) | 0.094 (0.143) [d=16] | 0.088 (0.134) [d=16] |
| HOG | cosine | 0.078 (0.104) | 0.082 (0.134) [d=256] | 0.081 (0.118) [d=32] |
| HOG | euclidean | 0.078 (0.104) | 0.079 (0.115) [d=64] | 0.078 (0.100) [d=16] |
| Colour + HOG | cosine | 0.093 (0.145) | 0.098 (0.162) [d=256] | 0.091 (0.136) [d=16] |
| Colour + HOG | euclidean | 0.093 (0.145) | 0.095 (0.161) [d=32] | 0.088 (0.144) [d=16] |
