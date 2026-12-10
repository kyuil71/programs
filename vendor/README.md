# vendor — 함께 넣어 둔 외부 오픈소스

K·Rhino 3D(`3d-modeling`)와 K·Shot(`3d-rendering`)은 실행할 때 외부 서버에서 아무것도 내려받지 않습니다. 필요한 라이브러리는 모두 이 폴더에 원본 그대로(수정 없이) 들어 있습니다.

| 폴더 | 쓰는 곳 | 출처 | 라이선스 |
|---|---|---|---|
| `three-0.187.0/` | K·Shot 3D 엔진 (필요한 파일만) | https://github.com/mrdoob/three.js (npm `three@0.187.0`) | MIT (`LICENSE`) |
| `three-0.170.0/` | K·Rhino 3D 엔진 (필요한 파일만) | 같음 (npm `three@0.170.0`) | MIT (`LICENSE`) |
| `three-gpu-pathtracer-0.0.28/` | K·Shot 패스 트레이서 | https://github.com/gkjohnson/three-gpu-pathtracer | MIT (`LICENSE`) |
| `three-mesh-bvh-0.9.18/` | 광선 추적 가속 구조 | https://github.com/gkjohnson/three-mesh-bvh | MIT (`LICENSE`) |
| `replicad-opencascadejs-1.2.1/` | NURBS·솔리드 커널 (OpenCascade, WebAssembly) | https://github.com/sgenoud/replicad (npm `replicad-opencascadejs`) | LGPL-2.1 (`LICENSE`) |
| `rhino3dm-8.32.1/` | Rhino `.3dm` 파일 읽기 | https://github.com/mcneel/rhino3dm | MIT (`LICENSE`) |
| `webm-muxer-5.1.4/` | 턴테이블 WebM 동영상 저장 | https://github.com/Vanilagy/webm-muxer | MIT (`LICENSE`) |

AI 노이즈 제거 코드와 Intel OIDN 가중치는 `3d-rendering/vendor/`, 사진 HDRI는 `3d-rendering/hdri/`에 있습니다.
