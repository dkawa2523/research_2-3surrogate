# 電磁場の観測と計算の省略　第21版

要約は EM21_Brief.pdf、導出と負の結果を含む詳細版は EM21_Observation_and_Computation.md。全て無次元の合成系で、実機のモデル・実測を含まない。実行対象は run 内。Python 3.12.16、Linux、g++ C++17、NumPy 2.3.5、SciPy 1.17.0、pandas 2.2.3、matplotlib 3.10.8。初回に4種類のC++演算を自動ビルドする。図の再生成には Noto Sans CJK JP を推奨。

## 収録データの確認

展開したフォルダの直下から実行する。

    python -m pip install -r requirements.txt
    cd run
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    python verify21.py
    python stats21.py
    python choice_stats21.py
    python resample21.py
    python figure21.py

verify21.py は収録ファイルの整合性と代表2設計の数値を照合する。resample21.py が本文の上位25%を各回再選定する群再標本化。choice_stats21.py は配分を固定した場合の参考区間を出す。後者の制約なし事後最小値と、16組制約を守った resample21.py の最小値は異なる。

## 全数の再計算

別のコピーで行う。収録済みの結果を上書きする。旧版の records.npz と results.csv は旧版再現用の入力。各段階で参照解を得る前に規則・予測を固定し、その後の採点時に照合している。CPUやコンパイラが変わると丸めの違いで厳密なハッシュが変わるため、同一環境で予測側から再実行する。

    python decomp21.py
    python causal21.py
    python factor21.py
    python factor21_height.py
    python factor21_local.py
    python factor21_stats.py
    python mix21.py
    python mix21_stats.py
    python make21.py
    python study21.py
    python eval21.py
    python study21.py bench
    python skip21.py
    python choices21.py cal
    python choices21.py
    python choice_eval21.py
    python choices21.py time
    python e2e21.py

続けて上記の集計を実行。時間測定は他の計算と重ねない。図以外のPDF・本文は執筆物であり自動生成はしない。

## ファイル対応

- diagnosis21.csv、causal21.csv は旧96設計の誤差分解、真値置換、同一保存容量での対照。TEとTMの物性推定の復元を修正したものに4を付けた。4は節点補間の次数。全点で一様な4次精度を保証しない。
- factor21.md と factor21*.csv は旧部材・電流の交換。数値の単位はポイント。それ以外の主要な誤差CSVは比率で、表示時に100倍する。
- mix21.md、mix21.csv、mix21_audit.csv は混合駆動の証明、二世界と近似法、残差検算。8設計から複数の振幅・位相を合成した。
- protocol21.md、pre21.csv、pre21.sha は192設計の計画、水平予測の署名と指標、整合検査。out21.csv の n=24 は復元物性での精密求解、n=0 は適応、ほかは補正格子。drive は h が水平、iq が鉛直比0.25で直交位相、eq が鉛直比1で同相。混合場は固定手順で採点時に計算する。skip21.csv は補正の省略条件の診断。
- choice_protocol21.md、choice_pre21.csv、route21.csv、choices21.sha は追加256設計の計画、予測署名、TEを追加する群、整合検査。choice_out21.csv は採点結果。フラグは各物性組単位で、選んだ群は両方10、その他はTM12とする。
- bench21.csv は192設計での記録からの推論時間。choice_time21.csv は追加群の工程別時間。e2e21.csv が追加群の2D生成を含む一括実測。乱数97で選ぶ群と無作為割当の期待誤差を区別する。計測値は環境依存。
