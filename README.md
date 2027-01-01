# Silhouette-Based Surface Modeling and Depth Synchronization for 3D Reconstruction

**실루엣 기반 외형 모델링 및 깊이 데이터 동기화를 통한 3D 형상 복원**

Additive Manufacturing WE-Meet · 2026.03 – 2026.06 · Team Function  
이승우, **설재훈**, 양삼렬

WE-Meet Project Presentation 장려상 (2026.07)  
[Project Presentation](docs/final-presentation.pptx)

## Overview

단일 2D 이미지로부터 생성형 AI를 활용하여 다중 시점 영상을 확보하고, 실루엣 기반 외형 모델링과 깊이 정보의 융합을 통해 3D 형상을 복원하는 프로젝트이다.

다수결 기반의 Voting Visual Hull을 이용하여 객체의 전체적인 기하 구조를 구성하고, Depth Estimation으로부터 얻은 국소 표면 정보를 기존 메쉬에 반영하는 **Synthesized Estimation Mapping (SEM)** 방식을 개발하였다. 복원된 3D 모델을 적층제조에 활용하는 것을 목표로 한다.

<p align="center">
  <a href="Image_Data/input-image.png"><img src="Image_Data/input-image.png" alt="Single input image" width="290"></a>
  <a href="Image_Data/reconstructed-mesh.png"><img src="Image_Data/reconstructed-mesh.png" alt="Reconstructed 3D mesh" width="324"></a>
  <br>
  <sub>Input image (left) and reconstructed 3D mesh (right)</sub>
</p>

## Problem Statement

단일 이미지 기반 3D 복원에서는 관측되지 않은 영역의 형상을 직접 파악하기 어려우며, 생성형 AI를 통해 확보한 다중 시점 이미지에도 객체의 크기, 자세 및 세부 형상 불일치가 발생할 수 있다. 또한 표면의 특징점이 부족한 객체는 특징점 대응을 이용한 카메라 자세 및 3D 구조 추정에 어려움이 있다.

실루엣 기반 복원은 여러 시점에서 관측되는 객체의 전체적인 외형을 구성할 수 있지만, 표면의 오목한 영역과 세부 굴곡을 직접 복원하기 어렵다. 반면 학습 기반 깊이 추정은 국소 표면 정보를 제공하지만, 추정된 깊이와 투영 좌표의 불일치로 인해 다중 시점 데이터를 그대로 결합하기 어렵다.

본 프로젝트에서는 실루엣 기반 외형을 기하학적 기준으로 활용하고, 정합된 깊이 정보를 이용하여 표면을 변형하는 방식으로 두 접근법의 특성을 상호 보완하고자 하였다.

## Method

### System Architecture

전체 3D 형상 복원 파이프라인은 다중 시점 영상 생성, Voting Hull 기반 외형 복원, 깊이 정보 추정 및 정합, SEM 기반 표면 변형으로 구성된다.

```text
Single Image → Generative Multi-view Video
                         │
           ┌─────────────┴─────────────┐
           ↓                           ↓
  Silhouette Extraction         Depth Estimation
           ↓                           │
      Voting Hull                      │
           └─────────────┬─────────────┘
                         ↓
           Silhouette & Depth Alignment
                         ↓
          Synthesized Estimation Mapping
                         ↓
               Reconstructed 3D Mesh
```

### Generative Multi-view Generation

단일 이미지로부터 다양한 시점에서 관측되는 객체의 외형 정보를 확보하기 위해 이미지 편집 기반 다중 시점 생성 및 Image-to-Video 생성 방식을 실험하였다.

- **Image-based Generation:** Qwen-Image-Edit 계열 모델을 이용하여 객체의 여러 회전 시점을 생성하고, 원본 이미지를 참조하는 방식으로 시점 간 형상 변화를 완화하고자 하였다.
- **Video-based Generation:** Wan2.2 기반 연속 회전 영상 생성 방식을 적용하여 360°에 걸친 다중 시점 데이터를 확보하는 방향으로 발전시켰다.

각 프레임에서 추출한 객체 마스크는 외형 복원에 활용하고, 깊이와 카메라 정보는 시점별 표면 정보를 대응시키는 데 활용한다.

### Voting Visual Hull

다중 시점 이미지에서 객체의 실루엣을 추출하고, 이를 3차원 복셀 공간에 투영하여 객체의 전체적인 형상을 복원한다.

일반적인 Visual Hull의 엄격한 교집합 조건을 완화하기 위해, 각 복셀이 유효한 시점의 실루엣 내부에 포함되는 횟수를 누적하는 Voting 방식을 적용하였다. 복셀 $\mathbf{x}$의 점유 여부는 다음과 같이 결정한다.

$$
V(\mathbf{x}) = \sum_{k=1}^{N} M_k(\pi_k(\mathbf{x}))
$$

$$
O(\mathbf{x}) = \mathbb{1}\left[V(\mathbf{x}) \geq \lceil\tau N\rceil\right]
$$

$M_k$는 $k$번째 시점의 이진 실루엣 마스크, $\pi_k$는 해당 시점의 투영 함수, $N$은 유효 시점 수, $\tau$는 투표 임계 비율이다.

256 × 256 × 256 복셀 격자에서 여러 투표 임계값을 비교하였으며, 최종 SEM 실험에서는 95% Voting Hull을 기반으로 생성한 메쉬를 사용하였다. 점유 영역의 표면은 Marching Cubes를 적용하여 삼각형 메쉬로 변환한다.

### Silhouette & Depth Alignment

Voting Hull을 각 시점의 카메라로 투영할 때, 생성 이미지의 실제 객체 마스크와 투영된 Hull 마스크 간에 크기 및 위치 불일치가 발생할 수 있다. 이를 완화하기 위해 두 실루엣의 초기 크기 및 위치 차이를 추정하고, 초점거리의 공통 스케일과 주점 위치를 조절한다.

$$
\begin{aligned}
f'_x &= s f_x, & f'_y &= s f_y \\
c'_x &= c_x+\Delta x, & c'_y &= c_y+\Delta y
\end{aligned}
$$

대표 24개 시점에서 실루엣의 중첩 정도를 기준으로 Powell 최적화를 수행하고, 산출된 스케일 $s$ 및 주점 이동량 $(\Delta x,\Delta y)$을 전체 시점에 적용한다. 카메라 외부 파라미터를 새롭게 추정하는 방식이 아니라, 기존 투영 모델의 내부 파라미터를 보정하는 방식이다.

Depth Anything 3 (DA3)로부터 추정된 시점별 깊이 정보는 원본 Voting Hull의 렌더링 깊이를 기준으로 정합한다. 이후 객체 마스크와 Hull 마스크가 겹치는 유효 영역에서 두 깊이의 차이를 계산하여 표면 변형에 활용한다.

$$
R_k(u,v) = \max\left(D_{k,\mathrm{aligned}}(u,v)-D_{k,\mathrm{hull}}(u,v),\ 0\right)
$$

양의 깊이 잔차를 사용하여 원본 Hull 표면보다 안쪽에 존재하는 면을 추정한다.

### Synthesized Estimation Mapping (SEM)

SEM은 다중 시점 깊이 정보를 기존 Voting Hull의 정점에 대응시킨 후, 원본 외형을 기준으로 연속적인 표면 변형장을 계산하는 방식이다.

1. 각 시점에서 원본 Hull의 깊이를 렌더링하고 DA3 깊이와 정합한다.
2. 정합된 깊이 잔차에 공간 필터링을 적용하여 연속적인 변형 영역을 구성한다.
3. 카메라에 투영된 가시 정점에 깊이 잔차를 샘플링한다.
4. 다중 시점의 관측 지지도 및 일치도를 고려하여 정점별 목표 변형량을 구성한다.
5. 인접 정점 간 변형의 연속성과 원본 Hull의 형상 보존을 고려한 반복적 평활화를 수행한다.

정점별 목표 변형량을 $t_i$, 해당 정점의 데이터 가중치를 $w_i$, 원본 Hull에 대한 가중치를 $w_h$, 평활화 강도를 $\lambda$로 정의하면, 변형장 계산 과정은 다음과 같이 표현할 수 있다.

$$
e_i^{(k+1)} = \max\left(0,\frac{w_i t_i+\lambda\overline{e}_{\mathcal{N}(i)}^{(k)}}{w_i+w_h+\lambda}\right)
$$

$\overline{e}_{\mathcal{N}(i)}^{(k)}$는 인접 정점의 이전 반복 변형량 평균이다. 목표 변형과 주변 정점의 연속성을 고려하여 완만한 변형장을 계산하고, 목표값과 평활화된 변형값의 차이를 세부 표면 보완에 활용한다.

최종적으로 산출된 변형량 $d_i$를 정점의 내부 법선 방향으로 적용한다.

$$
\mathbf{v}'_i=\mathbf{v}_i-d_i\mathbf{n}_i,\qquad 0\leq d_i\leq d_{\max}
$$

원본 Voting Hull을 참조 메쉬로 보존하고 변형량의 상한을 설정한다. 최종 메쉬를 저장하기 전 SDF 기반 내부 포함 여부를 검사하여, 원본 Hull의 외부로 벗어나는 정점을 보정하도록 구성하였다.

<p align="center">
  <a href="Image_Data/diagnostic_orthographic.png"><img src="Image_Data/diagnostic_orthographic.png" width="760" alt="Voting Hull and all-visible depth displacement"></a>
  <br>
  <sub>Original Voting Hull (top) and depth-guided surface displacement (bottom)</sub>
</p>

## Experiments

### Experimental Setup

생성형 AI로 제작한 오리 캐릭터를 대상으로 192개 다중 시점의 이미지 및 깊이 정보를 활용하여 3D 메쉬 복원 실험을 수행하였다. 기존 깊이 기반 변형 결과와 Silhouette Registration 및 다중 시점 일치도 처리를 적용한 개선 결과를 비교하였다.

<div align="center">

| Parameter | Value |
| :--- | :---: |
| Number of Views | 192 |
| Registration Views | 24 |
| Voting Hull Resolution | 256³ |
| Voting Threshold | 95% |
| Depth/Hull Balance | 0.55 |
| Surface Stiffness | 8.0 |
| Solver Iterations | 80 |
| Maximum Inward Displacement | 2.5% of Bounding Box Diagonal |

</div>

### Evaluation Protocol

- **Silhouette IoU:** 원본 이미지의 객체 마스크와 Voting Hull 투영 마스크의 교집합·합집합 비율을 전체 시점에 대해 평균한다.
- **Valid Pixels:** 두 마스크가 겹치고 유효한 깊이값이 존재하는 픽셀 수를 비교한다.
- **Depth Residual:** 각 시점의 유효 변형 영역에서 계산한 양의 깊이 잔차 중앙값을 시점별로 평균한다.
- **Vertex Displacement & Containment:** 정점의 변형량과 원본 Hull 내부 포함 조건에 따른 보정 정점 수를 확인한다.

$$
\mathrm{IoU}(M_k,H_k)=\frac{|M_k\cap H_k|}{|M_k\cup H_k|}
$$

$M_k$는 이미지에서 추출한 실루엣 마스크, $H_k$는 해당 시점에서 원본 Hull을 투영한 마스크이다. 여기서 IoU는 2D 투영 실루엣 정합 지표이며, 정답 3D 메쉬와의 Volumetric IoU를 의미하지 않는다.

## Results

### Silhouette Registration

<p align="center">
  <a href="Image_Data/silhouette_alignment_diagnostic.png"><img src="Image_Data/silhouette_alignment_diagnostic.png" width="355" alt="Silhouette alignment before registration"></a>
  <a href="Image_Data/silhouette_registration_optimized.png"><img src="Image_Data/silhouette_registration_optimized.png" width="355" alt="Silhouette alignment after registration"></a>
  <br>
  <sub>Original projection (left) and optimized silhouette registration (right)</sub>
</p>

정합 전에는 투영된 Hull의 크기와 위치가 원본 이미지의 실루엣과 다르게 나타났으나, 내부 파라미터 보정을 통해 다중 시점에서 경계의 일치도가 향상되었다.

### Qualitative Results

<p align="center">
  <a href="Image_Data/tail_before_after.png"><img src="Image_Data/tail_before_after.png" width="780" alt="Voting Hull, unregistered mesh and registered mesh comparison"></a>
  <br>
  <sub>Voting Hull · Unregistered · Registered + agreement guard</sub>
</p>

기존 변형 결과에서 나타났던 모자 챙, 몸체 및 꼬리 주변의 과도한 표면 변형이 실루엣 정합과 일치도 기반 처리 이후 감소한 것을 확인하였다. 원본 Hull의 전반적인 외형을 유지하면서 깊이 정보에 따른 표면 변형을 적용하였다.

### Quantitative Results

<div align="center">

| Metric | Unregistered | Registered + Agreement Guard |
| :--- | :---: | :---: |
| Mean Silhouette IoU ↑ (%) | 56.85 | **89.14** |
| Mean Valid Pixels per View ↑ | 54,466 | **86,879** |
| Mean per-view Median Depth Residual | 0.1765 | 0.0770 |
| Mean Vertex Displacement | 0.03151 | 0.00929 |
| Containment-adjusted Vertices | 2,410 | 26 |
| Unresolved Containment Vertices | 0 | 0 |

</div>

192개 시점의 평균 실루엣 IoU는 **32.29%p 향상**되었으며, 시점당 평균 유효 픽셀 수는 약 59.5% 증가하였다. 평균 정점 변형량과 내부 포함 조건에 따른 보정 정점 수도 각각 약 70.5%, 98.9% 감소하였다.

이 결과는 정합 및 다중 시점 일치도 처리를 적용한 실험에서 투영 불일치와 과도한 표면 변형이 감소하였음을 보여준다. 두 결과에는 일치도 처리 설정의 차이도 있으므로 정합만의 독립적인 효과를 측정한 결과는 아니며, 깊이와 변형량은 메쉬 좌표계의 값으로 실측 길이 오차를 의미하지 않는다.

### Mesh Reconstruction

<div align="center">

| Mesh Property | Unregistered | Registered |
| :--- | :---: | :---: |
| Vertices | 144,902 | 144,902 |
| Triangle Faces | 289,800 | 289,800 |
| Unique Edges | 434,700 | 434,700 |
| Connected Components | 1 | 1 |

</div>

두 결과의 메쉬는 동일한 삼각형 연결 구조를 유지하며, 모든 모서리가 두 개의 삼각형에 연결되는 것을 확인하였다. 최종 메쉬는 OBJ 및 정점별 변형량을 색상으로 표현한 PLY 형식으로 저장하였다.

## Repository Structure

```text
WE-Meet-3D-Reconstruction/
├── src/
│   └── da3_voting_hull_region_sculpt.py
├── results/
│   ├── unregistered/
│   └── registered/
├── Image_Data/
├── docs/
│   ├── final-presentation.pptx
│   └── references.md
└── README.md
```

- [src/](src/): 실루엣 정합, 깊이 잔차 기반 정점 변형 및 메쉬 시각화의 핵심 구현.
- [results/](results/): 정합 전후 실험 결과 및 메쉬 파일(OBJ, PLY), 정점별 변형·지지도·일치도 데이터(NPZ), 실험 설정과 시점별 평가 기록(JSON).
- [Image_Data/](Image_Data/): 입력 이미지, 복원 형상 및 정합·표면 변형 비교 이미지.
- [docs/](docs/): 최종 프로젝트 발표자료 및 참고문헌.

본 저장소는 팀 프로젝트의 핵심 구현 코드와 보존된 실험 결과를 정리한 것으로, 원본 입력 영상·DA3 추론 데이터 및 일부 보조 모듈은 포함하지 않는다. 본인의 주요 기여는 자체 모델의 정량적 평가 및 실험 결과 분석이다.

## References

- [Full reference list](docs/references.md)
