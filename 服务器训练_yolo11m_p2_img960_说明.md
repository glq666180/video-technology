# 鏈嶅姟鍣ㄨ缁冭鏄庯細YOLO11m-P2 灏忕洰鏍囨娴嬪ご瀹為獙

## 1. 瀹為獙鐩殑

鏈疄楠屽湪 YOLO11m 鐨勫熀纭€涓婂鍔?P2/4 灏忕洰鏍囨娴嬪ご锛岀敤浜庡寮烘ā鍨嬪缁嗗皬瑁傜紳銆佸急绾圭悊鐥呭鐨勬娴嬭兘鍔涖€?
瀵规瘮鍏崇郴寤鸿濡備笅锛?
```text
YOLO11m + imgsz=960
YOLO11m-P2 + imgsz=960
```

杩欐牱鎶ュ憡涓彲浠ユ槑纭垎鏋愶細鍦ㄦā鍨嬩富浣撳拰杈撳叆鍒嗚鲸鐜囧熀鏈竴鑷寸殑鎯呭喌涓嬶紝澧炲姞 P2 灏忕洰鏍囨娴嬪ご鏄惁鏀瑰杽閬撹矾鐥呭妫€娴嬫晥鏋溿€?
## 2. 鏈疄楠屾柊澧炴枃浠?
鏈嶅姟鍣ㄤ笂闇€瑕佹湁杩欎簺鏂囦欢锛?
```text
models/yolo11m-p2.yaml
scripts/02_train_yolo1.py
scripts/09_eval_yolo.py
scripts/train_yolo11m_p2_img960_server.sh
```

鍏朵腑锛?
- `models/yolo11m-p2.yaml`锛氭柊澧?P2/4 妫€娴嬪ご鐨勬ā鍨嬬粨鏋勩€?- `02_train_yolo1.py`锛氬凡鏀寔 `--pretrained` 鍙傛暟銆?- `09_eval_yolo.py`锛氳缁冨悗瀵煎嚭娴嬭瘯闆嗘€讳綋鍜?per-class 鎸囨爣銆?- `train_yolo11m_p2_img960_server.sh`锛氫竴閿缁冨拰璇勪及鑴氭湰銆?
## 3. 涓€閿缁冨懡浠?
杩涘叆椤圭洰鏍圭洰褰曪細

```bash
cd ~/瑙嗛鎶€鏈湡鏈ぇ浣滀笟/road_damage_project/road_damage_project
```

杩愯锛?
```bash
bash scripts/train_yolo11m_p2_img960_server.sh
```

榛樿閰嶇疆锛?
```text
model yaml: models/yolo11m-p2.yaml
pretrained: yolo11m.pt
epochs: 50
imgsz: 960
batch: 8
workers: 4
device: 0
```

## 4. 鎵嬪姩璁粌鍛戒护

濡傛灉鏈嶅姟鍣ㄦ病鏈夊悓姝ヤ竴閿剼鏈紝鍙互鐩存帴杩愯锛?
```bash
python scripts/02_train_yolo1.py \
  --data data/road_damage.yaml \
  --model models/yolo11m-p2.yaml \
  --pretrained yolo11m.pt \
  --epochs 50 \
  --batch 8 \
  --imgsz 960 \
  --device 0 \
  --workers 4 \
  --name train_all_countries_yolo11m_p2_img960 \
  --exist-ok
```

璁粌瀹屾垚鍚庤瘎浼帮細

```bash
python scripts/09_eval_yolo.py \
  --model runs/detect/train_all_countries_yolo11m_p2_img960/weights/best.pt \
  --data data/road_damage.yaml \
  --split test \
  --imgsz 960 \
  --batch 8 \
  --device 0 \
  --name test_eval_train_all_countries_yolo11m_p2_img960 \
  --out-summary outputs/csv/test_eval_train_all_countries_yolo11m_p2_img960_summary.csv \
  --out-per-class outputs/csv/test_eval_train_all_countries_yolo11m_p2_img960_per_class.csv
```

濡傛灉鏈嶅姟鍣ㄦ病鏈?`09_eval_yolo.py`锛屽彲鐢?Ultralytics 鍛戒护璇勪及锛?
```bash
yolo detect val \
  model=runs/detect/train_all_countries_yolo11m_p2_img960/weights/best.pt \
  data=data/road_damage.yaml \
  split=test \
  imgsz=960 \
  batch=8 \
  device=0 \
  project=runs/detect \
  name=test_eval_train_all_countries_yolo11m_p2_img960 \
  exist_ok=True
```

## 5. 鏄惧瓨鍜屽苟琛岃缁冨缓璁?
濡傛灉鍗曠嫭璺?YOLO11m-P2锛屽彲浠ュ厛浣跨敤锛?
```text
batch=8
workers=4
```

濡傛灉褰撳墠鏈嶅姟鍣ㄨ繕鍦ㄥ悓鏃惰缁冨叾浠栨ā鍨嬶紝涓嶅缓璁竴寮€濮嬫妸 batch 鎻愬埌 16銆侾2 澶翠細澧炲姞楂樺垎杈ㄧ巼鐗瑰緛鍥捐绠楅噺鍜屾樉瀛樺崰鐢ㄣ€?
濡傛灉鏄惧瓨涓嶈冻锛屾妸 batch 闄嶅埌 4锛?
```bash
python scripts/02_train_yolo1.py \
  --data data/road_damage.yaml \
  --model models/yolo11m-p2.yaml \
  --pretrained yolo11m.pt \
  --epochs 50 \
  --batch 4 \
  --imgsz 960 \
  --device 0 \
  --workers 4 \
  --name train_all_countries_yolo11m_p2_img960_b4 \
  --exist-ok
```

## 6. 璁粌瀹屾垚鍚庝笅杞界殑鏂囦欢

```text
runs/detect/train_all_countries_yolo11m_p2_img960/
outputs/csv/test_eval_train_all_countries_yolo11m_p2_img960_summary.csv
outputs/csv/test_eval_train_all_countries_yolo11m_p2_img960_per_class.csv
```

## 7. 鎶ュ憡琛ㄨ堪寤鸿

鍙互鍐欙細

> 閽堝閬撹矾瑁傜紳鐩爣缁嗛暱銆佸昂搴﹁緝灏忕殑闂锛屾湰瀹為獙鍦?YOLO11m 妫€娴嬪ご涓鍔?P2/4 灏忕洰鏍囨娴嬪垎鏀紝浣挎ā鍨嬪湪鍘熸湁 P3/P4/P5 澶氬昂搴︽娴嬪熀纭€涓婅繘涓€姝ュ埄鐢ㄦ洿楂樺垎杈ㄧ巼鐨勬祬灞傜壒寰侊紝浠庤€屽寮哄灏忓昂搴︾梾瀹冲尯鍩熺殑瀹氫綅涓庤瘑鍒兘鍔涖€?
瀵规瘮琛ㄥ缓璁細

| 瀹為獙 | 妯″瀷 | 妫€娴嬪昂搴?| imgsz | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---:|---:|---:|---:|---:|
| 妯″瀷澧炲己 | YOLO11m | P3/P4/P5 | 960 | 寰呭～鍐?| 寰呭～鍐?| 寰呭～鍐?| 寰呭～鍐?|
| 灏忕洰鏍囧寮?| YOLO11m-P2 | P2/P3/P4/P5 | 960 | 寰呭～鍐?| 寰呭～鍐?| 寰呭～鍐?| 寰呭～鍐?|


