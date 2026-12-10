# 포함된 외부 오픈소스 (K·Shot AI 노이즈 제거)

| 폴더 | 내용 | 출처 | 라이선스 |
|---|---|---|---|
| `denoiser/` | 브라우저에서 OIDN 신경망을 WebGPU로 실행하는 코드 (`denoiser` 2.1.0, dist 중 필요한 5개 파일) | https://github.com/pmndrs/denoiser | MIT (`denoiser/LICENSE`) |
| `oidn-weights/` | Intel Open Image Denoise 학습 가중치 `.tza` (LDR + 알베도·노멀 가이드 모델, 기본·small) | https://github.com/RenderKit/oidn (배포: pmndrs/denoiser-weights `models-v3`) | Apache 2.0 (`oidn-weights/LICENSE.txt`) |

파일은 원본 그대로이며 수정하지 않았습니다.
