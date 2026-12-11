# K·Shot Bridge — Blender 애드온

K·Shot(브라우저)에서 만든 장면을 설치된 Blender의 **EEVEE** 또는 **Cycles**로 렌더하고, 결과 이미지를 K·Shot으로 돌려보냅니다.

## 설치 (처음 한 번)

1. `kshot_bridge.zip`을 내려받습니다 (압축을 풀지 않습니다). K·Shot의 **렌더 ▸ Blender로 렌더하기 (연결 안내)** ▸ [애드온 내려받기]로도 받을 수 있습니다.
2. Blender에서 **편집 ▸ 환경 설정 ▸ 확장 기능**(Edit ▸ Preferences ▸ Get Extensions) ▸ 오른쪽 위 **⌄** ▸ **디스크에서 설치…**(Install from Disk…)로 zip을 고릅니다. zip을 Blender 창에 끌어다 놓아도 됩니다.
3. 속성 패널 ▸ **렌더** 탭 아래 **K·Shot 연결** 패널에 "실행 중 — 127.0.0.1:8765"가 보이면 준비 끝입니다.

## 사용

- Blender를 켜 둡니다 (최소화해도 됩니다).
- K·Shot의 [렌더] 창에서 엔진을 **Blender EEVEE** 또는 **Blender Cycles**로 고르고 [렌더 시작]을 누릅니다.
- 브라우저가 "로컬 네트워크의 기기에 액세스" 권한을 물으면 **허용**합니다.
- 넘어간 장면은 Blender의 **K·Shot** 장면에 남아 있어 Blender에서 직접 손볼 수 있습니다.
- Blender에서 진행 중인 렌더는 Blender 창에서 **Esc**로 멈출 수 있습니다.

## 동작 방식

- Blender가 이 PC 안에서만 접속을 받습니다 (`127.0.0.1:8765`). K·Shot 사이트(kyuil71.github.io)와 이 PC의 로컬 주소에서 온 요청만 받고, 다른 웹사이트의 요청은 거부합니다.
- K·Shot이 보내는 것: 모델·소재·라벨(glTF 2.0 바이너리), 환경 HDR, 카메라, 조명, 렌더 설정. 임시 파일은 시스템 임시 폴더(`kshot_bridge`)에 만들고 정리합니다.
- Cycles는 지원되는 GPU(NVIDIA OptiX/CUDA, AMD HIP, 인텔 Arc oneAPI)가 있으면 자동으로 쓰고, 없으면 CPU와 Intel OIDN 노이즈 제거로 렌더합니다.

## 호환

Blender 4.2 이상 (확장 형식). Blender 5.3.1 모듈(bpy)로 EEVEE·Cycles 왕복 렌더를 검증했습니다.

라이선스: GPL-3.0-or-later (Blender 애드온 규칙).
