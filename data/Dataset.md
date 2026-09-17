# Dataset

## CoinCo

### Raw (`coinco.xml`)

```xml
<document>
  <sent MASCfile="NYTnewswire9.txt" MASCsentID="s-r0" >
    <precontext>
    </precontext>
    <targetsentence>
    A mission to end a war
    </targetsentence>
    <postcontext>
    AUSTIN, Texas -- Tom Karnes was dialing for destiny, but not everyone wanted to cooperate.
    </postcontext>
    <tokens>
      <token id="XXX" wordform="A" lemma="a" posMASC="XXX" posTT="DT" />
      <token id="4" wordform="mission" lemma="mission" posMASC="NN" posTT="NN" problematic="no" >
        <substitutions>
          <subst lemma="calling" pos="NN" freq="1" />
          <subst lemma="campaign" pos="NN" freq="1" />
          <subst lemma="dedication" pos="NN" freq="1" />
          <subst lemma="devotion" pos="NN" freq="1" />
          <subst lemma="duty" pos="NN" freq="1" />
          <subst lemma="effort" pos="NN" freq="1" />
          <subst lemma="goal" pos="NN" freq="2" />
          ...
        </substitutions>
      </token>
      <token id="XXX" wordform="to" lemma="to" posMASC="XXX" posTT="TO" />
      <token id="5" wordform="end" lemma="end" posMASC="VB" posTT="VV" problematic="no" >
        <substitutions>
          ...
        </substitutions>
      </token>
      ...
    </tokens>
  </sent>
  ...
</document>
```

`<document>` 안에 여러 `<sent>`(총 2,474개)가 존재한다.
각 `<sent>`는 한 문장(`targetsentence`)과 그 앞 뒤 문맥(`precontext`/`postcontext`), 문장 속 token들(`tokens`), 그리고 각 token의 대체어(`substitutions`)로 구성된다. 여기서 `<token>`은 subword가 아니라 단어 단위다.

| Element/Attribute | Description | Parsing (Key) |
|---|---|---|
| `sent@MASCfile`, `sent@MASCsentID` | 원 출처 파일, 문장 ID | X |
| `<precontext>`, `<postcontext>` | 문장의 앞 뒤 문맥 | X |
| `<targetsentence>` | 문장 (앞 뒤 개행 포함 → `clean_text()`로 정리) | O (`text`) |
| `token@wordform` | 문장에 나타난 표면형 (e.g., "merged") | X |
| `token@lemma` | 기본형 (e.g., "merge") | O (`lemma`) |
| `token@posMASC` | 품사, Penn Treebank tag (e.g., NN, VB, JJ, etc.) | O (`pos`) |
| `token@posTT`, `token@problematic` | TreeTagger 품사, annotation flag | X |
| `token@id` | Target token이라면 실제 번호, 비대상(e.g., 관사)이라면 `"XXX"` | X |
| `<substitutions>` / `<subst>` | 대체어 목록 | O (없으면 그 token은 yield하지 않음) |
| `subst@lemma` | 대체어 기본형 (공백 포함 가능, e.g., "stock owner") | O (`substitute`) |
| `subst@freq` | 대체어를 제안한 annotator 수 (랭킹 기준) | O (top-1 추출을 위한 정렬에 사용) |
| `subst@pos` | 대체어 품사 | X |

> **Note.** `lemma` 또는 top-1 `substitute`가 여러 단어인 token은 버린다 (e.g., "deal with"). $\Delta\mathrm P$는 문장 속 하나의 위치를 masking해 target vs. substitute를 비교하므로 둘 다 단일 단어여야 한다. multi-word는 hyphen 단어가 공백으로 쪼개진 경우(e.g., "e commerce" ← "e-commerce")와 원래 여러 단어인 구(e.g., "deal with")가 섞여 있다.

### After Parsing (`coinco.jsonl`)

`substitutions`가 있는 각 content token을 하나의 `record`로 parsing한다. `substitute` key는 freq 최댓값(top-1) 대체어 하나에 mapping된다. 위 예시의 첫 문장("A mission to end a war")에서 yield되는 3개의 `record`는 다음과 같다:

```json
{"text": "A mission to end a war", "lemma": "mission", "pos": "NN", "substitute": "goal"}
{"text": "A mission to end a war", "lemma": "end", "pos": "VB", "substitute": "stop"}
{"text": "A mission to end a war", "lemma": "war", "pos": "NN", "substitute": "fight"}
```

cf. 관사와 `to`는 대체어가 없으므로 제외되어, target은 3개(mission, end, war)뿐이다.

| Field | Description |
|---|---|
| `text` | 문장 (`clean_text()` 적용) |
| `lemma` | Target word의 기본형 |
| `pos` | Target word의 품사 (`posMASC`) |
| `substitute` | Top-1 대체어 (freq 최대) |

## Natural Stories

10개의 story를 사람이 읽으며 측정한 self-paced reading time을 제공한다.

- `item`: Story 번호 (1–10)
- `zone`: Story 내 단어의 위치 번호 (1–N, N은 story의 총 단어 수)
    참가자에게 보여주는 하나의 조각이 하나의 `zone`이며, 하나의 `zone`은 대개 하나의 단어에 mapping된다 (단어에 붙어 있는 구두점 포함). `zone`의 번호는 문장 경계와 무관하게 연속으로 매겨진다.
- `RT`: 하나의 `zone`을 읽는 데 걸린 시간 (ms)

`(item, zone)`이 모든 raw 파일을 잇는 key이고, `RT`는 실험의 target 변수이다.

### Raw

핵심 raw 파일은 다음과 같다:
- `all_stories.tok`(표면형): `record()`가 읽어 jsonl 생성에 사용
- `all-parses-aligned.txt.penn`(품사): `record()`가 읽어 jsonl 생성에 사용
- `processed_RTs.tsv`(**RT**): jsonl에 넣지 않고 **실험 수행 시 `(item, zone)`으로 join**

#### `all_stories.tok`

Story별로 단어를 나열한 표이다. Parsing 수행 시 `_load_surfaces()`가 이를 `(item, zone): 표면형`의 dict로 읽고, `record()`가 문장 복원 시 각 `zone`의 단어를 그러한 dict에서 조회한다.

| `word` (표면형) | `zone` | `item` |
|---|---|---|
| If | 1 | 1 |
| you | 2 | 1 |
| were | 3 | 1 |
| ... | ... | ... |
| England, | 10 | 1 |
| you | 11 | 1 |
| ... | ... | ... |

(Story 1: "If you were to journey to the North of England, you would come to a valley ...")

#### `all-parses-aligned.txt.penn`

각 문장을 Penn Treebank로 구문 분석한 파일로, `(ROOT ...)` tree 하나가 한 문장이다. 첫 문장의 원본 tree는 다음과 같다:

```
(ROOT
  (S
    (SBAR (IN If/1.1)
      (S
        (NP (PRP you/1.2))
        (VP (VBD were/1.3)
         (S (NP (-NONE- *)) (VP (TO to/1.4)
            (VP (VB journey/1.5)
          (PP (TO to/1.6)
            (NP
              (NP (DT the/1.7) (NNP North/1.8))
              (PP (IN of/1.9)
                (NP (NNP England/1.10.1)))))))))))
    (, ,/1.10.2)
    (NP (PRP you/1.11))
    ...
```

실제로 사용하는 부분은 단말 leaf인 `(POS surface/item.zone[.sub])`뿐이다 (e.g., `(NNP England/1.10.1)`, `(, ,/1.10.2)`). 내부 노드(`S`/`NP`/`VP` 등)와 `(-NONE- *)` 같은 trace는 표면형(surface)과 `item.zone`이 없어 무시된다.

- `item.zone`: Leaf가 속한 `(item, zone)` (`all_stories.tok`을 이 파일과 잇는 key)
- `sub`: 한 `zone`이 여러 leaf로 쪼개진다면 붙는 하위 번호 (e.g., "England," → "England"가 `.1`, ","가 `.2`)
    Hyphen 단어는 숫자 대신 문자열 `word`가 붙는다 (e.g., `long-bearded/1.55.word`, 총 34개 zone). `_LEAF` 정규식은 이 형태도 leaf로 받아야 한다.

구두점에 해당하는 `POS`(품사)는 `,` `.` `:` `-LRB-` `-RRB-` `#` `$` 와 여는/닫는 따옴표 tag(opening/closing quote)이다.

<details>
<summary>cf. 각 tag의 의미</summary>

`-LRB-` `-RRB-` `#` `$` 모두 Penn Treebank의 symbol/punctuation류 tag이다 (엄밀히 말하자면 `#`/`$`는 "기호"이나, 실험의 covariate 계산에서는 non-content로 함께 취급한다).

- `-LRB-`: **L**eft **R**ound **B**racket = 여는 소괄호 `(`
- `-RRB-`: **R**ight **R**ound **B**racket = 닫는 소괄호 `)`
- `#`: 파운드 tag
- `$`: (파운드를 제외한) 통화 tag
- ``` `` ```: 여는 따옴표 (opening quote)
- `''`: 닫는 따옴표 (closing quote)

</details>
<br>

> **Note.** jsonl에는 각 `zone`을 대표 품사인 `pos`와 구두점 포함 여부를 나타내는 `punct`로 저장한다.
> - `pos`: `zone`의 구두점이 아닌 content leaf의 품사
>   i.e., `sub` 번호가 아니라 `POS`로 판별하므로, 구두점이 단어 뒤(`sub=2`, e.g., "England,"의 `,`)든 앞(`sub=1`, e.g., "'What"의 여는 따옴표)이든 실제 단어(content leaf)의 품사가 `zone`에 mapping된다.
>   Content leaf가 없는 all-punct zone(485문장 중 18개, e.g., 따옴표만 있는 조각)만 예외적으로 `pos`가 구두점 tag이다.
> - `punct`: `zone`의 leaf 중 하나라도 구두점이면 `True`
>   구두점이 붙은 단어를 실험 시 별도의 covariate로 다루기 위한 장치이다.
>
> e.g., `zone` 10의 "England,"는 `.penn`에서 `England/.1`(NNP)와 `,/.2`(`,`)의 leaf로 나타나고, jsonl로 저장 시 `pos="NNP"`, `punct=True`가 부여된다.

#### `processed_RTs.tsv`

참가자가 특정 story의 특정 `zone`을 읽은 시간을 기록한 표이다. 실험에서 실제로 사용하는 파일이며, (jsonl로 저장해 두지 않고) 실험을 수행하며 `(item, zone)`으로 이 표의 `RT`(reading time)를 join한다.

| Column | Description |
|---|---|
| `WorkerId` | 참가자 ID |
| `WorkTimeInSeconds` | 참가자의 전체 작업 시간 |
| `correct` | 이해도 문제 정답 수 |
| `item` | Story 번호 |
| `zone` | 단어 위치 |
| `RT` | 읽기 시간 (ms) |
| `word` | 표면형 단어 |
| `nItem` | `(item, zone)`을 읽은 참가자 수 |
| `meanItemRT`, `sdItemRT` | `(item, zone)`별 RT의 산술평균, 표준편차 |
| `gmeanItemRT`, `gsdItemRT` | 기하평균, 기하표준편차 |

| `WorkerId` | ... | `item` | `zone` | `RT` | `word` | ... |
|---|---|---|---|---|---|---|
| A3QJPB0NZU5PY1 | ... | 1 | 1 | 637 | If | ... |
| A2RPQGUWVZPX7U | ... | 1 | 1 | 1222 | If | ... |
| A11KMPAZSE5Q0Q | ... | 1 | 1 | 416 | If | ... |

각 행은 하나의 `(item, zone)`에 대한 참가자별 측정값이므로, `nItem`, ..., `gsdItemRT`의 통계량 열은 그룹(참가자) 내에서 동일하다. 즉, 단어 "If"(`(1,1)`)의 `RT`가 참가자별로 637, 1222, 416, ...로 쌓인다.

> **Note.** `RT`는 `processed_RTs.tsv`에서 `(item, zone)`별로 직접 집계한다. `processed_wordinfo.tsv`도 같은 집계를 담지만 쓰지 않는다. 공식 README(2025-05-12)가 SPR 데이터의 1-position 재정렬을 알리며 (재정렬된 데이터로의) 재분석을 권장하는데, 갱신을 명시한 파일은 `processed_RTs.tsv`뿐이고 두 파일의 `meanItemRT`도 어긋난다 (e.g., `(item, zone)`이 `(1, 1)`로 같은 경우에 대해 578.96 vs. 369.01).

### After Parsing (`naturalstories.jsonl`)

`(ROOT ...)` tree 하나(한 문장)를 하나의 `record`로 parsing한다 (총 485개). `record()`가 `.tok`의 표면형으로 문장을 복원하고(`text`), penn tree의 leaf에서 각 `zone`의 대표 `pos`와 `punct`를 정해 `words`에 담는다. 위 예시(story 1의 첫 문장)의 `record`는 다음과 같다:

```json
{
  "text": "If you were to journey to the North of England, you would come to a valley ...",
  "item": 1,
  "words": [
    {"zone": 1, "pos": "IN", "punct": false},  // If
    {"zone": 2, "pos": "PRP", "punct": false},  // you
    ...
    {"zone": 10, "pos": "NNP", "punct": true},  // England,
    ...
  ]
}
```

| Field | Description |
|---|---|
| `text` | 문장 (`.tok` 표면형을 `zone` 순으로 이어 `clean_text()` 적용) |
| `item` | Story 번호 |
| `words` | `zone` 순 list. 각 원소 = `{zone, pos, punct}` |
| `words[].zone` | 단어 위치 (`(item, zone)`으로 `RT`와 join) |
| `words[].pos` | `zone` 대표 POS (content leaf 기준) |
| `words[].punct` | `zone`에 구두점 leaf가 붙었는지 (covariate) |

cf. 상술했듯 `RT`는 jsonl에 존재하지 않는다. `RT`는 실험 수행 시 `words[].zone`을 `processed_RTs.tsv`의 `(item, zone)`과 join해 붙인다.
이 join은 `data/rt.py`가 담당한다 (`load_rt`: `(item, zone)`별 RT 집계, `token_words`: 토큰 → 공백 단어 index → `zone`, `join_rt`: 토큰 표 → 단어 표 + RT). Entropy 산출(`data/hidden.py`, `playground/exp2_*`)은 토큰 단위 `(sample_id, token_pos)`에서 끝나고, RT 쪽 처리는 전부 `rt.py`에 둔다. `python -m data.rt`로 jsonl과 RT의 `(item, zone)` coverage를 점검한다.
