# 第20版　2D観測と3D局所吸収電力

EM_Local_Power.md は図を含む本体。最初に第1、10、12、13、17節を参照。すべて無次元の合成渦電流問題。校正用の軸対称計算はベッセルモードに分けた円筒、対象は導電性の完全導体境界付き立方体。実測やプラズマ連成結果を含まない。

## 収録結果の検算

Python 3.12、Linux、g++（C++17）。C++は初回に -O3 -march=native -ffast-math でコンパイルする。図は Noto Sans CJK JP がある環境で作成した。以下はZIP展開先から実行する。

    python -m pip install -r requirements.txt
    (cd run && python verify.py)
    (cd run && python verify.py smoke)
    (cd theory && python duality.py)

最初の verify はCSV、本文の数値、予測固定のハッシュを照合。smoke はC++をコンパイルし、予測と背景の残差検査、代表3設計の参照解との突き合わせも行う。実験と同一のCPUでなくても相対差を許容。厳密なハッシュはCPU・コンパイラにより変わるので、全面再実行では必ず予測を同じ環境で先に生成する。ハッシュはローカルの整合検査で外部事前登録ではない。

## 再実行

既存のCSVや入力を置き換えるため、再計算は展開先の別コピーで行う。以下の順序で run 内から実行する。時間測定は他のジョブを同時実行しない。計算環境により最良設定が変わる。再計算後には verify の固定数値より、各スクリプトにある保存則と残差の検算を優先する。

    python make.py
    python testrec.py
    python pilot.py
    python pilot2.py
    python design.py
    python bench.py
    python score.py
    python summary.py
    python repeat.py
    python isolate.py
    python stress.py
    python cycle.py
    python unknown.py freeze
    python unknown.py time
    python unknown.py eval
    python order.py
    python breakdown.py
    python falsify.py
    (cd ../theory && python scaling.py && python edge.py && python duality.py)
    (cd ../pair && python pair.py)
    python figs.py

- 第19版から引き継いだ共通部分は model.py、observation.py、forward.py、generate.py、solve.py、screen.py、spatial.py、charge.cpp、vector.cpp。旧版の関数も含む。今回の起点は design.py と unknown.py。旧版のファイルを単体で実行する必要はない。
- pair は旧96設計を再解析する。theory は小系の厳密反例、有限変化での恒等式、1辺の吸収最大、非対称性の次数を検証する。各フォルダにも詳細を記した。run/vertical.csv が電流面を回転した対照。
- make.py が真物性と2D記録を生成。温度やプラズマの学習データは使わない。records.py で復元、predict20.py で粗格子計算。入力は複素場、駆動、周波数、格子、部材ラベルと深さ対応、物性を制限する範囲。records.npz の te3 と tm3 が主試験の2件。te、tm は同じ離散格子の診断用で、主試験の both はこの2列を読まない。fresh.npz は追加の64設計用。
- 予備試験は材料組0〜3、設計300〜315。主試験は材料組4〜27、設計400〜495。追加は材料組28〜43、設計600〜663。各組で4設計を共有。参照解そのものは保存しない。設計・乱数は固定し、予測時の局所分布を小数10桁に丸めたハッシュを採点時に検証。入力と予測を固定する手順は pre.sha と pre2.sha。主要2試験で参照解を使った追加解析や事後の設定選択は手順を分けている。
- 統計の単位は設計。標準的な損失は全セルの相対L2ノルム。真の物性と予測の物性から、それぞれ別に電力を計算。未知配置試験のみ各設計の8条件で相対二乗損失の平方根を取ってから設計平均。単一候補の最悪損失や、全候補平均の平方根と区別する。

## 表の読み方

- results.csv の i は設計、obs は情報条件、k は下記の数値解法、n は1辺の粗格子点数。pre/post は電位の赤黒過緩和回数、m はベクトルの局所Jacobi回数、tol は粗格子解の相対残差許容値。P は局所電力、E は全場、Ez は軸方向、total と peak は総電力と最大値の誤差。rev、rz は反転した対象での誤差。methods.csv は集計後の百分率、他のCSVは特記しない限り比率。ms はミリ秒。
- obs の both は両方向を復元。te、tm は一方の記録だけ。avg は材料と方向の6値、plane と axial はそれぞれ面内のみ、軸のみ深さ分布を保持。reverse は反転。ideal は保存格子で解いたTM、true、true_avg は真値を使う診断。pairs.csv は主試験での二点下限など。
- k の C は直接粗格子、L と M は高波数背景を後で復元、D と X は差分源を先に計算する二次場。L、D は母材平均、M、X は深さ別の母材。B、V、F は電位補正を先にも使用し、背景は順に層状・母材平均・定数2。3D物性本体はすべて同じ推定値を使用。Bの pre=1,post=7,n=10,tol=0.01,m=0 が主設定。m=3 が観測の比較用。cycle.csv では pos=1 がベクトル更新も1回前に移す別実装。
- unregistered.csv の mean6、forward、even は同じ1回の計算に入力する情報を変えた。even の接尾辞は数値解法の違い。optimum は8精密解から作る理論上の最適中心。breakdown.csv は同じリスクの二乗分解。order.csv の変化率は8設計での精密解の試験。
- run/figs.py は figures の6図を更新。分布の再計算は predict20.py の field、power を使用する。シミュレーションの入出力と集計値を含む。実験を実装した計算手法について、先取権や一般の数値解法に対する一律の優位を主張しない。
