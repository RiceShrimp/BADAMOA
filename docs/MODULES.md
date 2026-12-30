# 모듈

밖에서 만든 라벨링 프로그램을 설치 파일 하나로 BADAMOA에 붙이는 방법입니다. 앞은 쓰는 방법, 뒤는 모듈을 만드는 사람이 지킬 규격(contract 1)입니다.

모듈과 BADAMOA는 서로의 코드를 import하지 않습니다. 오가는 것은 설정과 결과 파일, 표준 출력의 이벤트, 화면 메시지뿐입니다. 그래서 라이선스나 라이브러리 버전이 달라도 함께 쓸 수 있고, 모듈이 잘못되어도 그 작업만 실패합니다.

## 쓰는 방법

### 설치 · 켜기 · 빼기 (관리자)

설치는 오토라벨의 Open-Voca 자리에서 바로 하고, 업데이트 · 끄기 · 빼기는 설정 → **모듈**에서 합니다. 모듈의 모델은 오토라벨 화면에 등록한 모델과 함께 나옵니다(`fixed`는 Closed-Voca, `text`는 Open-Voca).

| 하는 일 | 되는 것 |
|---|---|
| **설치** · 파일로 | `.moamod` 파일을 올립니다. 새 모듈은 바로 켜집니다 |
| **설치** · 주소로 | Hub가 `https` 주소에서 파일을 받아 똑같이 확인하고 설치합니다. 닫힌 곳이면 접근 키를 `Authorization: Bearer`로, 준 주소의 서버에만 보냅니다(다른 곳으로 넘어가면 보내지 않음). `Accept: application/octet-stream`을 함께 보냅니다. 이 PC나 내부망으로 가는 주소는 관리자가 확인해야 받습니다. 실패하면 아무것도 남지 않습니다 |
| 같은 이름의 파일 올리기 | 새 버전으로 바뀝니다. 꺼 둔 모듈은 꺼진 채로 바뀝니다. 돌고 있던 실행은 시작할 때의 버전으로 끝까지 돕니다 |
| **업데이트** | 파일이나 보관한 주소에서 새 버전으로 바꿉니다 |
| **끄기** | 오토라벨에서 그 모델들이 사라집니다. 돌고 있던 실행은 끝까지 돕니다 |
| **빼기** | 모듈 파일과 보관한 주소 · 접근 키를 지웁니다. 데이터셋에 넣은 라벨과 버전, 실행 기록은 남고, 다시 설치하면 기록이 이어집니다. 도는 작업이 있으면 뺄 수 없습니다 |

규격 번호(`contract`)가 이 BADAMOA가 아는 번호와 다르면 켜지지 않고 이유가 나옵니다. 쓰고 있는 모듈 위에 그런 파일을 올리면 거절하고 쓰던 버전을 그대로 둡니다.

> 모듈의 코드는 오토라벨용 서버에서 MOA 프로그램의 계정으로 돕니다. 믿을 수 있는 곳에서 만든 파일만 올리세요.

### 돌리기

- 서버는 **오토라벨용** 역할이 있고 MOA가 0.124.0 이상이어야 합니다. 서버마다 처음 쓸 때 모듈의 환경을 설치합니다.
- 이미지가 없는 서버를 고르면 그 버전의 이미지를 먼저 받습니다.
- 박스(Det) 데이터셋에만 돌립니다. 모듈의 결과가 박스뿐이라 윤곽이나 키포인트를 잃지 않게 하려는 것입니다.
- GPU를 고르지 않으면 CPU로 돌고, 모듈에는 GPU가 보이지 않습니다.

### 결과를 데이터셋에 넣기

오토라벨의 기록 화면은 **작업 중에** 넣는 길만 보여 줍니다. 넣은 뒤 확인은 검수에서 하고, 버전으로 확정하기 전에는 통째로 되돌릴 수 있습니다([설명서 7.4](MANUAL.md#74-모듈)). 기록 화면은 데이터셋에 없는 클래스를 함께 추가하고, 돌린 뒤에 새 버전이 나왔으면 최신 라벨에 넣습니다. 이 화면이 하는 일은 모듈이 꺼져 있어도 됩니다. 아래 두 길은 모듈의 자체 화면이 쓰는 규격(`runs.apply`)이고 그대로입니다.

**작업 중에**(`draft`)
- 라벨 이름이 모두 데이터셋의 클래스에 있어야 합니다. 없는 이름이 있으면 그 이름을 알려 주고, 그 자리에서 작업 중에 클래스를 더할 수 있습니다.
- 이번 실행이 다루지 않은 클래스의 라벨은 그대로 둡니다.
- 모듈이 읽은 뒤에 라벨이 바뀐 이미지와, 사람이 화면에서 고친 라벨은 건드리지 않습니다. 사람이 이 실행의 결과를 보고 정한 이미지는 정한 대로 들어갑니다.
- 결과를 다시 정한 뒤 또 넣으면 이 실행이 넣은 라벨만 바뀝니다. 그사이 새 버전을 만들었어도, 이 실행을 넣은 작업 중이 남아 있으면 거기에 넣습니다.

**새 버전으로**(`version`)
- 실행의 라벨 목록이 새 버전의 클래스가 됩니다. split은 그대로이고, 이전 버전과 작업 중은 바뀌지 않습니다.
- 모듈이 읽지 못한 이미지는 "아직 안 함"으로 들어갑니다.

**기존 라벨은 말없이 사라지지 않습니다**(둘 다 같음)

- 이름을 정하지 못한 기존 라벨(`was`가 있는 `unsure`)은 작업 중에 넣으면 원래 클래스 그대로 둡니다. 새 버전에 그 클래스가 없으면 가릴 곳으로 둡니다. 그런 라벨이 몇 개인지 `unnamed`로 알립니다.
- `compare`의 `map`으로 이은 기존 라벨이 결과(`by`가 original인 라벨, `was`가 있는 `unsure`, `hide`) 어디에도 없으면 아무것도 넣지 않고 이유를 알립니다. 사람이 정한 이미지는 정한 대로 봅니다.
- 넣을 수 없는 이유는 넣기 전에도 `runs.get`의 `blocked`로 나옵니다.

**라벨의 출처**(둘 다 같음)

어느 라벨이 어디서 왔는지는 이미지마다 남습니다. 모듈이 읽었을 때의 라벨과 결과를 비교해 정하고, 모듈이 적은 `by`는 쓰지 않습니다.

| 이미지 | 출처 |
|---|---|
| 사람이 이 실행에서 정함(라벨을 그대로 두기로 한 것도 같음) | 정한 사람 |
| 라벨이 그대로임. `map`에서 이름 하나로 이은 클래스, 번호만 바뀐 클래스, 이번에 다루지 않아 빠진 클래스는 바뀐 것으로 보지 않음 | 원래 라벨의 출처(가져오기, 고친 사람 등) |
| 모듈이 하나라도 더하거나 빼거나 옮기거나 이름을 정함(`map`에서 이름 여럿으로 이은 클래스가 다른 이름이 된 것 포함) | 모듈 |
| 아무도 라벨하지 않은 이미지에서 모듈이 빠짐없이 찾았는데 없어 배경이 됨 | 모듈 |
| 모듈이 읽지 못함 | 원래 라벨의 출처 |

**정하지 않은 곳이 남은 이미지**(둘 다 같음)

무엇인지 정하지 못한 자리는 **가릴 곳**으로 라벨과 함께 보관합니다. 학습하고 평가할 때 그 자리를 회색으로 칠한 사본을 쓰므로 배경으로 배우지 않습니다. 원본 이미지는 바뀌지 않습니다.

| 이미지 | 가릴 곳이 되는 것 |
|---|---|
| 사람이 정하지 않음 | 남은 `unsure`와 `hide` |
| 사람이 정하지 않았고, 결과나 그 줄에 `"paint_unsure":false`가 있음 | `hide`만. 줄에 적힌 값(`true`도 있음)이 결과의 값보다 먼저입니다 |
| 사람이 정함 | 정하면서 남긴 `hide`만 |

이름을 정하지 못한 기존 라벨은 이 표를 따르지 않고 위의 규칙을 따릅니다.

- `seen`은 그대로 "빠짐없이 본 라벨"로 남습니다. 가릴 곳이 있다고 학습에서 빠지지 않습니다.
- 이번에 다루지 않은 클래스의 가릴 곳은 원래 있던 대로 둡니다.
- 칠하는 규칙: 가릴 곳을 하나씩 보고, 라벨 박스 안은 남깁니다. 다만 가릴 곳의 90% 이상을 혼자 품는 다른 이름의 라벨(사람이 든 물건에서 사람)은 그 자리에서는 없는 것으로 봅니다. `hide`는 이름이 없어 모든 라벨과 다른 이름입니다.
- 칠한 넓이가 이미지의 절반을 넘으면 그 이미지는 학습에서 빠지고, 몇 장인지 실행 기록에 남습니다.
- 가릴 곳이 있는 이미지 수는 넣기 전에는 `runs.get`의 `painted`로, 넣은 뒤에는 `runs.apply`의 `painted`로 나옵니다.

### 추론 화면에서 쓰기

켜진 모듈의 모델은 추론 화면의 모델 목록에도 나옵니다. 한 서버에 `describe`를 물어 모델을 알고, 볼 때마다 `run`을 한 번 부릅니다(이미지 몇 장이나 영상의 화면 64장씩, `labels`는 `null`, `compare`는 `null`, `settings`는 기본값). 라벨과 함께 `unsure`도 점수대로 보여 줍니다. 모듈이 따로 할 일은 없습니다. 볼 때마다 새로 시작하므로 켜 두는 모델보다 느립니다.

## 규격 (contract 1)

1. 모듈은 자기 가상환경, 자기 프로세스, 받은 폴더(`out`, `cache`)만 씁니다. 원본 이미지와 라벨은 읽기만 하고, Hub의 DB를 열지 않습니다.
2. BADAMOA가 실행을 잃었다고 보거나(연결 끊김, 다시 켜짐) 사람이 멈추면 모듈의 프로세스를 자식까지 끝냅니다. 끝내기 전에 정리할 시간을 주지 않습니다.
3. 모르는 이벤트와 필드는 서로 무시합니다. BADAMOA는 보관하지 않은 필드의 이름을 작업 기록에 한 번 남깁니다. 필드를 더하는 것은 같은 번호에서 할 수 있고, 뜻을 바꾸거나 빼면 번호를 올립니다.

### 설치 파일

`<name>-<version>.moamod`는 zip입니다. 맨 위에 `module.toml`이 있고 나머지는 모듈 마음대로입니다. 링크, 폴더 밖을 가리키는 경로, 암호가 걸린 zip은 거절합니다.

```toml
contract = 1
name = "my-labeler"             # 영문 소문자로 시작, 소문자 · 숫자 · -, 2~31자
title = "우리 라벨러"
version = "1.0.0"
description = "여러 모델로 라벨을 답니다"
kind = "labeler"
license = ""

[environment]                   # 처음 쓰는 서버에 설치
requirements = ["torch>=2.3"]   # 비우면 서버의 Python으로 (표준 라이브러리만)
python = "3.12"
torch = true                    # 서버의 GPU 드라이버에 맞는 PyTorch

[entrypoints]
describe = "python main.py module describe --config {config}"
run = "python main.py module run --config {config}"

[screen]
entry = "web/module.html"       # 자체 화면 (없어도 됨)
```

### 실행

설치 파일을 푼 폴더에서 진입점을 부릅니다. `{config}`는 JSON 파일의 경로입니다. 모든 설정에 `contract`, `action`, `out`(결과를 쓸 폴더), `cache`(실행 사이에 남는 폴더), `device`(`"cpu"`, `"0"`, `"0,1"`)가 있습니다. 서버의 토큰은 넘기지 않습니다.

표준 출력에서 `@@module `로 시작하는 줄은 JSON 이벤트이고, 다른 줄은 작업 로그가 됩니다.

**describe**: 이 서버에서 할 수 있는 것을 이벤트 하나로 알립니다.

```
@@module {"event":"describe","contract":1,"module":{"name":"my-labeler","version":"1.0.0"},"models":[…],"settings":[…]}
```

- `models`: `{"id","name","kind":"fixed"|"text","family","ready":bool,"classes":[{"id":0,"name":"car"}],"about","seconds":0.03|null,"gb":1}`. `text`(말로 찾는 모델)는 `classes`가 빈 목록입니다. `gb`는 GPU 메모리입니다. 없어도 되는 필드: `needs_gpu`(CPU로 돌릴 수 없음), `download_gb`(처음 쓸 때 받는 크기. 화면에 "처음 쓸 때 받음 · N GB"로 나옴), `one_of`(같은 값을 적은 모델은 한 모델의 여러 모드. 화면에서 하나만 고르게 함)
- `settings`: `{"key","title","type":"choice"|"text"|"number","choices":[[값,이름]],"default","help","when":"compare"|"text"|"mixed"|""}`. 없어도 되는 필드: `place`("labels"면 다른 설정과 떨어져 찾을 라벨 아래에 나옴), `needs`(모델 id의 목록. 이 가운데 하나가 함께 돌 때만 쓸 수 있음)

**run**

```json
{"contract":1,"action":"run","out":"…","cache":"…","device":"cpu",
 "models":["detector-a","text-b"],
 "labels":[{"name":"truck","words":["truck"],"from":{"detector-a":["small_truck","large_truck"]}}],
 "images":"/…/images.jsonl",
 "compare":{"mode":"check","map":{"truck":["truck"],"vehicle":["car","truck"],"etc":"hide"}},
 "settings":{}}
```

- `labels`: 순서가 라벨 번호입니다. `from`은 고정 클래스 모델의 클래스 이름, `words`는 말로 찾는 모델에 줄 말입니다.
- `images.jsonl`: 한 줄에 `{"id":"…","path":"…","w":1920,"h":1080,"labels":[["car",cx,cy,w,h],…]|null}`. 좌표는 화면에 보이는 방향 기준 0~1입니다. `null`은 아직 라벨 안 함, `[]`는 봤는데 없음입니다.
- `compare`: `null`이면 기존 라벨을 쓰지 않습니다. `mode`는 `check`(확인만)나 `add`(빠진 것을 더함), `map`은 기존 클래스 → 라벨 이름의 목록 또는 `"hide"`입니다.

이벤트

- `{"event":"progress","stage":"detect","model":"detector-a","done":120,"total":4000}` (stage: inputs, detect, write)
- `{"event":"live","image":"<id>","model":"…","boxes":[[라벨 번호,cx,cy,w,h,점수],…]}`
- `{"event":"error","message":"…"}` 뒤에 0이 아닌 종료 코드. 이 말이 화면에 실패 이유로 나옵니다
- `{"event":"result","files":{"labels":"labels.jsonl","findings":"findings.jsonl"},"paint_unsure":true,"summary":{"images","labels","added","unsure","findings","seconds"}}` (파일은 `out` 안에 있어야 함. `summary.excluded`는 `{"단어": 뺀 박스 수}`이고 없어도 됨. `paint_unsure`는 없어도 되고, 없으면 `true`)

**labels.jsonl**: 한 줄에 `{"id","labels":[[번호,cx,cy,w,h],…],"scores":[점수|null,…],"by":["original"|"model",…],"unsure":[[번호,cx,cy,w,h,점수],…],"hide":[[cx,cy,w,h],…],"among":[[번호,…]|null,…],"was":["기존 클래스"|null,…],"seen":[번호,…]}`. 읽지 못한 이미지는 `{"id","error":"…"}`입니다. `labels`는 실행 뒤 그 이미지의 라벨 전체, `unsure`는 라벨로 넣지 않은 애매한 박스, `seen`은 빠짐없이 찾은 라벨의 번호입니다. `unsure`나 `hide`가 있어도 `seen`에서 빼지 않습니다. 넣을 때 BADAMOA가 가릴 곳으로 보관합니다([위](#결과를-데이터셋에-넣기)). 줄에 `"paint_unsure":false`를 더하면 그 이미지의 `unsure`는 보관하지도 칠하지도 않습니다.

`among`과 `was`는 `unsure`와 순서와 개수가 같은 목록이고, 없으면 모두 null로 봅니다. 여러 라벨에 이은 기존 라벨의 이름을 정하지 못했으면 `unsure`에 넣고, `among`에 고를 수 있는 번호들을, `was`에 원래 클래스 이름을 적습니다.

**findings.jsonl**: 한 줄에 `{"id","word":"…"|없음,"kind":"missing"|"ghost"|"class"|"double"|"shift"|"size"|"new","score":0~1,"box":[cx,cy,w,h],"label":labels의 순번|null,"to":번호|null}`.

Hub는 결과를 한 줄씩 확인합니다. 없는 라벨 번호, 0~1 밖의 좌표, 보낸 적 없는 이미지 id, 두 번 나오는 이미지가 있으면 그 실행은 이유와 함께 실패하고 데이터셋은 바뀌지 않습니다.

실행을 멈추면 모듈과 모듈이 띄운 프로세스를 모두 끝냅니다.

### 화면

오토라벨 화면은 아래의 호출로 모듈을 부르므로 모듈이 화면을 가져올 필요는 없습니다. 가져온 화면은 설정 → 모듈의 **이 모듈의 자체 화면**에서 열립니다.

`screen.entry`는 정적 웹 페이지입니다. `sandbox="allow-scripts allow-forms allow-downloads"` iframe에 뜨고, 같은 출처 권한과 네트워크 요청이 없습니다(CSP). 페이지와 같은 폴더(그 아래 포함)의 html · js · css · json · 그림 · 글꼴 파일만 읽을 수 있습니다. 그림은 이 Hub의 것과 `data:` · `blob:`만 됩니다.

화면은 `postMessage`로만 말합니다.

- 요청 `{"moa":1,"id":"…","call":"runs.start","args":{…}}` → 답 `{"moa":1,"id":"…","result":…}` 또는 `{"moa":1,"id":"…","error":"…"}` (`id`는 답에 그대로 돌아옴)
- BADAMOA가 먼저 보내는 것 `{"moa":1,"push":"theme"|"run","data":…}`: 테마 이름, 또는 바뀐 실행(`runs.get`의 답)

| call | args | result |
|---|---|---|
| `hello` | | `{contract, host, theme:"light"\|"dark", user, project:{id,name}\|null}` |
| `projects.list` | | `[{id,name}]` |
| `projects.pick` | `{project}` | `{}` |
| `datasets.list` | `{project}` | `[{id,name,version,release,images,labelled,classes:[{name,boxes}]}]` |
| `servers.list` | | `[{id,name,online,installed,gpus:[{index,name,busy,free_gb}]}]` |
| `module.describe` | `{server}` | `{state:"ready"\|"running"\|"failed", description, error}` |
| `runs.start` | `{release,server,gpus,name,models,labels,compare,settings}` | `{id}` |
| `runs.list` | `{project}` | `[{id,name,state,created,summary}]` |
| `runs.get` | `{id}` | `{id,name,state,progress,live,summary,error,request}` |
| `runs.stop` | `{id}` | `{}` |
| `runs.images` | `{id,offset,limit,filter}` | `{total,items:[{id,name,url,thumb,w,h,row,findings,decision}]}` |
| `runs.decide` | `{id,image,decision}` | `{}` |
| `runs.apply` | `{id,as:"draft"\|"version",name}` | `{release,images,labels}` |

- `state`: queued, running, done, failed, stopped
- `filter`: all, unsure, findings, `findings:<kind>`, decided, empty, `label:<번호>`. `empty`와 `label:`은 사람이 정한 것이 있으면 그것을 봅니다
- `gpus`(`runs.start`): GPU 번호의 목록. 비우면 CPU
- `busy`: 참/거짓. 다른 작업이나 사람이 쓰고 있어 지금 고르기 어려움
- `limit`: 200까지
- `decision`: `{labels:[[번호,cx,cy,w,h],…],hide:[…],open:[…]}` 또는 `null`(되돌림). `open`은 없어도 됩니다. 이미지의 다른 박스는 정했지만 아직 이름을 고르지 않은 기존 라벨의 `unsure` 순번이고, 사람이 정하지 않은 것과 똑같이 다룹니다. `was`가 없는 순번은 거절합니다
- `projects.pick`: 화면에서 프로젝트를 바꿨다고 알립니다. BADAMOA의 다른 화면도 그 프로젝트로 열리고, 다음 `hello`의 `project`가 이것입니다. 볼 수 없는 프로젝트면 오류로 답합니다
- `module.describe`: 서버와 모듈 파일마다 한 번 묻고 기억합니다. 실패는 한 번 알리고, 다시 부르면 다시 묻습니다. `{"again":true}`를 더하면 기억한 것이 있어도 다시 묻습니다

BADAMOA가 규격에 더해 주는 필드(없는 호스트도 있으니 없어도 되게 쓰세요)

- `runs.get`: `painted`(가릴 곳이 있는 이미지 수. 사람이 정하거나 되돌릴 때마다 바뀜), `unnamed`(이름을 정하지 못했고 실행의 라벨에도 없는 기존 라벨 수), `blocked`(끝난 실행을 지금 넣을 수 없는 이유 `{"draft":"…","version":"…"}`. 빈 글이면 넣을 수 있음. 데이터셋에 없는 클래스 때문이면 `missing: {"release","classes"}`도 있고, BADAMOA가 화면 위에 **클래스 더하기** 단추를 보임), `partial`(일부만 라벨이 되는 이미지 수. 늘 0), `waiting`(기다리는 이유), `created`, `project`, `job`, `applied`(넣은 기록), `module_version`. `live`에는 그 이미지의 `name`, `url`, `thumb`, `w`, `h`
- `runs.list`: `project`, `applied`
- `summary`: `unanswered`(결과가 없는 이미지 수)
- `runs.apply`: `unchanged`(이미 같은 이미지), `skipped`(건드리지 않았거나 결과가 없는 이미지), `painted`(가릴 곳이 있는 이미지. 작업 중에 넣을 때 `skipped`인 이미지는 세지 않음), `unnamed`(이름을 정하지 못한 기존 라벨 수), `partial`(늘 0), `version`

작은 예는 저장소의 `tests/fake_module`에 있습니다. 표준 라이브러리만 쓰는 모듈입니다.
