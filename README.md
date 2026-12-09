# Nano-Unmark (`v1.0.0`)

나노바나나(Google Gemini) 생성 이미지의 우측 하단 반투명 스파클(`✦`) 워터마크를 덧칠이나 흐림 보간 없이 **역알파 블렌딩(Reverse Alpha Blending)** 으로 수학적 역산하여 원본 픽셀 색상을 복원하는 순수 Rust 데스크톱·CLI 도구입니다.

> **적용 범위**: 본 도구는 눈에 보이는 우측 하단 반투명 스파클 로고의 색값 역산 복원 전용이며, 비가시성 디지털 워터마크(SynthID 등)는 건드리지 않습니다.

---

## 핵심 원리

Google Gemini / 나노바나나는 우측 하단 고정 위치에 반투명 흰색 스파클 로고를 표준 알파 합성으로 얹습니다:

```text
Watermarked = alpha * 255 + (1 - alpha) * Original
```

검은 배경(`#000000`)에서 측정된 픽셀별 알파 맵(`alpha`)을 이용하면 원본 픽셀을 정확히 역산할 수 있습니다:

```text
Original = clamp(round((Watermarked - alpha * 255) / (1 - alpha)), 0, 255)
```

- **해상도 규격 자동 판별**: 가로·세로가 모두 `1024px` 초과이면 `96×96` (여백 `64px`), 그 외에는 `48×48` (여백 `32px`) 기준 맵을 자동 선택합니다.
- **배경 픽셀 무결성**: 기준 맵 외곽의 미세 노이즈를 제거하여 스파클 바깥 픽셀을 단 1비트도 변경하지 않습니다.
- **오훼손 방지 자동 감지**: 공간 NCC, Sobel 기울기 방향 정렬도, 복원 전후 경계 에너지 감소 여부를 종합 판단해 워터마크가 없는 이미지는 자동으로 건너뜁니다.
- **적응형 미세 보정**: 무손실 PNG 원본은 보간 없는 정확 역산을 적용하고, JPEG 압축 손실이나 미세 위치 어긋남이 감지된 경우에만 서브픽셀 오프셋(`dx, dy`)과 알파 게인(`gain`)을 자동 보정합니다.

---

## 사용 방법

단일 실행 파일(`nano-unmark.exe`) 하나로 네이티브 GUI와 고속 CLI를 모두 지원합니다.

### 1. GUI 모드 (더블 클릭 또는 인자 없이 실행)

```powershell
.\nano-unmark.exe
```

- **단일 복원**: 이미지 드래그&드롭 → 우측 하단 확대 뷰에서 Before/After 분할 커튼 비교 및 6배 증폭 차이(Diff) 확인 → 무손실 PNG 저장
- **일괄 처리**: 여러 파일·폴더를 추가해 멀티코어 병렬 복원 (진행률 확인 및 즉시 중단 지원)
- **캘리브레이션**: 워터마크 모양이 바뀌었을 때 검은 배경 샘플 이미지에서 새 알파 맵 추출 및 즉시 적용

특정 이미지를 GUI로 바로 열려면:

```powershell
.\nano-unmark.exe --gui sample.png
```

### 2. CLI 모드

실행 파일 위에 이미지나 폴더를 바로 드래그&드롭하거나 명령어로 실행할 수 있습니다.

```powershell
# 단일 이미지 복원 (기본 출력: photo_clean.png)
nano-unmark remove photo.png

# 출력 경로 지정 및 순수 고정 좌표 역산
nano-unmark remove photo.png -o restored.png --mode exact

# 폴더 재귀 일괄 복원 (원본 폴더 구조 유지)
nano-unmark remove ./generated_folder --recursive --out-dir ./restored_folder

# 워터마크 유무·신뢰도만 수정 없이 진단 (JSON 출력 지원)
nano-unmark detect ./generated_folder --recursive --json

# 검은 배경 샘플 이미지에서 커스텀 알파 맵 추출
nano-unmark calibrate black_sample.png -o custom_map.png
```

---

## 빌드 및 테스트

Rust 1.80+ 환경에서 표준 Cargo 명령어로 빌드 및 검증합니다.

```powershell
# 단위·통합 테스트 실행
cargo test

# 릴리즈 단일 바이너리 빌드 (target/release/nano-unmark.exe)
cargo build --release
```

---

## 라이선스

- 본 프로젝트 소스 코드는 MIT 라이선스를 따릅니다.
- 내장된 기준 알파 맵(`assets/bg_48.png`, `assets/bg_96.png`)의 원저작자 및 MIT 라이선스 전문은 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)를 참고하세요.
