# K·Shot 렌더 스튜디오

K·Rhino 3D(`../3d-modeling`)에서 만든 모델을 받아 렌더링만 하는 KeyShot 스타일 브라우저 렌더러입니다 (단일 `index.html`).

- **모델 받기**: K·Rhino 문서(`.k3d.json`, NURBS 브렙·SubD·메시·지정한 소재까지), STEP, OBJ, STL, Rhino 3DM, glTF/GLB
  같은 브라우저라면 툴바의 **K·Rhino 최근 작업**으로 K·Rhino의 자동 저장본을 바로 불러옵니다.
- **실시간 패스 트레이싱** (three-gpu-pathtracer): 움직이면 미리보기, 멈추면 점점 선명해짐
- **라이브러리**: CMF 소재 61종(K·Rhino와 같은 이름), 색상 팔레트, 내장 스튜디오 HDRI 12종 + Poly Haven 온라인 HDRI, 내 소재
  소재·색상을 부품 위로 끌어다 놓기 (Shift = 같은 소재 부품 전체)
- **프로젝트 패널**: 장면(부품·보이기·메시 품질) · 소재(유형별 속성·패턴·이미지 텍스처) · 환경(밝기·회전·배경·접지 그림자/반사 바닥) · 조명(프리셋·반사 횟수·보조 조명) · 카메라(저장 뷰·렌즈·피사계 심도) · 이미지(해상도·톤 매핑·노출)
- **렌더**: 출력 해상도(×0.5/×1/×2)·샘플 수·노이즈 제거·투명 배경, PNG/JPEG/WebP 저장
- 작업은 브라우저에 자동 저장되고, `.kshot.json` 프로젝트 파일로 옮길 수 있습니다.

PC 데스크톱 브라우저(Chrome·Edge, WebGL2) 전용입니다.

열기: https://kyuil71.github.io/programs/3d-rendering/
