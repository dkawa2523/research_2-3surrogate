# 電磁気の出力感度と流体への移行　第22版

EM22_Final.md は数式・結果・反例・解釈。EM22_Brief.pdf は5ページの要約。各実験は無次元の合成データを内部で生成する。外部の非公開データは不要。

## 環境

Linux x86-64、Python 3.12.16、g++（C++17）、requirements.txt のバージョンで実行。数値計算は BLAS 1スレッド、参照解のバッチ生成は4〜6プロセス。multiprocessing の fork を前提とする。図を再描画する場合に Noto Sans CJK JP が必要。C++は初回import時に各作業フォルダにコンパイルする。modal22.cpp は主試験用の 24×24×8 固定。前版から継承した校正コードの読み込みに必要なソースも同梱。Pythonの依存パッケージを導入した環境で以下を実行する。

## 保存済み結果の確認

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    python verify.py
    cd run
    python stats22.py
    python audit_stats.py
    python equal.py
    python cross.py read
    python bound22.py
    cd ../flow3
    python stats.py
    cd ../fluid
    python stats.py

verify.py は検算値と判定結果を検査する。時刻の保証はしない。stats22、cross、bound22 は派生集計を上書きする。割合のままの err、gap 等は100倍で百分率。performance22.csv の P、pilot各表の P は百分率。計時 ms はミリ秒。

## 数値計算を初めから行う

保存した結果を保持したい場合はコピーで実行。上記の環境変数を設定し、再現フォルダの直下から始める。予測生成と採点を対で実行する。他マシンでは浮動小数点やCSVの末尾桁が変わり得るので、保存済みの予測検算値と別環境の再計算を混ぜない。

    cd run
    python roi_forecast.py
    python roi_eval.py
    python aircheck22.py
    python cross.py plan
    python cross.py
    python bound22.py
    python plan22.py make
    python plan22.py
    python plan22.py bench
    python score22.py
    python stats22.py
    python linear22.py pred
    python linear22.py
    python audit22.py
    python audit22.py score
    python audit_stats.py
    python equal.py
    cd ../fluid
    python transfer.py
    python evaluate.py
    python stats.py
    cd ../flow3
    python forecast.py
    python score.py
    python stats.py
    cd ../run
    python figure22.py
    python maps22.py

主たる保存結果は以下。

| 調べること | ファイル |
|---|---|
| 境界と駆動 | run/roi_plan.csv は事前の判定、roi_results.csv は次数、roi_raw.csv は両候補の差 |
| 絶縁層と収支 | run/aircheck22.csv と aircheck22.md |
| 位相を揃えたコイルの混合 | run/cross_plan.csv、cross_results.csv、cross_raw.csv |
| 有限振幅の事後上界検査 | run/bound22.csv。計算に参照電場は不要。比較時に roi_raw.csv を読む |
| 128設計 | run/records22.npz、pred22.csv、err22.csv、clock22.csv、performance22.csv、case22.csv |
| 厳密な一次式24設計 | run/linear_plan.npz、linear22.csv。主群の first、T は更新した物性との積を含む別の近似であり一次式の検証には使わない |
| 追加64設計 | run/audit_clock.csv の stamp に事前予測の検算値、audit_score.csv に採点値 |
| 流体 | flow3/README.md は3速度成分、fluid/README.md は十分発達断面の対照。各フォルダの out.csv は参照解との比較 |

時計の再現には専有CPUが望ましい。各設定は全設計に共通で、予測器が正解を見て設定を選ぶことはない。集計時の最良設定・凸包は評価後の解析。予備候補を調べた pilot22.py、pilot2.py、pilot3.py は本試験の再計算には不要。
