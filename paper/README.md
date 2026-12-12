# 논문 초안

DecompEvolve 논문의 LaTeX 원고입니다. Overleaf 무료 플랜은 Git 동기화를 지원하지 않으므로 **이 폴더를 원본으로 두고**, Overleaf는 컴파일 확인과 공동 저자 공유에만 씁니다.

## 구성

```text
paper/
├── main.tex          # 문서 설정과 섹션 순서 (*ACL 양식)
├── acl.sty           # *ACL 공식 스타일 (acl-org/acl-style-files d5adc82, 수정 금지)
├── acl_natbib.bst    # *ACL 공식 참고문헌 스타일
├── sections/         # 섹션별 본문. 각 파일 상단의 Sources 주석이 근거 자료 위치
├── figures/          # 그림 (PDF/PNG). main.tex 에서 graphicspath 로 지정
├── tables/           # 결과 표 .tex 조각. \input{tables/...} 로 삽입
└── references.bib    # 참고문헌
```

## 투고처와 양식

*ACL 공식 양식(ACL Rolling Review)으로 작성합니다. ARR 본 학회 short paper와 *ACL 워크숍이 같은 양식을 쓰기 때문에, 투고처가 바뀌어도 원고를 다시 짤 필요가 적습니다.

- 1순위: ARR short paper. 본문 4쪽, 채택 시 5쪽이며 참고문헌과 부록은 쪽수 제한이 없습니다. 사이클은 [ACL 2027 CFP](https://www.aclweb.org/portal/content/acl-2027-first-call-papers)를 확인합니다. ACL 2027 short 마감은 2027-01-04로 실험 일정상 빠듯하므로, 그다음 ARR 사이클(EMNLP 2027 등)을 기본으로 봅니다.
- 2순위: *ACL 2027 워크숍(에이전트, 추론, 최적화 관련). ACL 양식을 그대로 씁니다.
- 대안: ICML 2027 워크숍(2027-08-05~06, [ICML 2027 일정](https://icml.cc/Conferences/2027/Dates)). 이 경우 ICML 스타일 파일로 바꿔야 합니다.

`\usepackage[review]{acl}` 은 익명 심사본(줄번호 포함)입니다. 저자명이 보이는 공유본은 `preprint`, 카메라레디는 `final` 로 바꿉니다. 필수 사항은 다음과 같습니다.

- `Limitations` 섹션(`sections/limitations.tex`)이 없으면 심사 없이 탈락합니다. 이 섹션은 쪽수에 포함되지 않습니다.
- 심사본은 익명이어야 합니다. 저장소 링크, 팀원 이름, 학교명을 본문에 넣지 않습니다.
- ARR 제출 시 Responsible NLP checklist를 작성하고, AI 도구 사용을 신고합니다.
- `acl.sty` 는 수정하지 않습니다. 여백, 글꼴, 줄 간격을 바꾸면 탈락할 수 있습니다.

쪽수는 투고 직전 마지막 단계에서 맞춥니다. 그전까지는 분량을 신경 쓰지 않고 구체적인 내용(예시, 수식, 설계 근거, 실제 사례)을 빠짐없이 본문에 씁니다. 줄일 때 부록으로 옮길 부분은 그때 정합니다.

## Overleaf 반영

처음 한 번은 zip 으로 만들어 Overleaf 의 New Project → Upload Project 로 올립니다.

```bash
cd paper
zip -r overleaf_upload.zip main.tex acl.sty acl_natbib.bst references.bib sections figures tables -x '*.gitkeep'
```

이후에는 바뀐 파일만 Overleaf 파일 트리의 Upload 로 덮어씁니다. Overleaf 에서 직접 고친 내용은 해당 파일을 내려받아 이 폴더에 반영한 뒤 커밋합니다. 양쪽에서 같은 파일을 동시에 고치지 않습니다.

## 작성 규칙

- 수치는 `results/` 의 완료 결과에서만 가져옵니다. 표에는 출처 파일을 주석으로 남깁니다.
- 미완성 부분은 `\todo{...}` 로 표시합니다. 투고 전에 모두 지웁니다.
- 환자 데이터, 병원 식별 정보, 개인 식별 정보는 넣지 않습니다.
