# Arプラズマの2Dから3Dへの作用素学習

[研究の判断基準](3D_Research_Charter.md) · [現在の方針と次の検証](Ar_Multi2D.md)

2026年12月25日。7＋5回法の比較は終了した。次は2Dの複数物理場を学習中に教師として与える効果を調べる。下記の再現手順が対象とするのは従来の位相移送の研究であり、新しい4群比較は未実施。

## 過去の検証　反転に必要な方位波数

2026年12月24日。前回 ArDesign9 の軸対称9平衡、3D学習点、比較対象の学習済み係数と検証専用の108掃引を引継いだ。詳細な目的は3D_Research_Charter.mdを参照。今回は方位打ち切りの影響、初期化の効果、条件側の情報を残す効果を区別した。ここでの3D参照は同じ離散方程式の数値解で、実機測定ではない。

## 研究ノートと検証手順

[一つの空間位相から3D分布と反転を予測する](reports/ArPrinciple.pdf) の再現一式。当時の追加実験は [balance/README.md](balance/README.md)、波数4を追加した反例は [balance/counter.md](balance/counter.md) に手順を記載した。報告書に出てくる二つの配布ZIPは、このディレクトリ内に展開して統合済み。

作業場所はこのディレクトリ。再集計はCSVや図を更新するので、保存した結果を残す場合はコピー内で実行する。

    source base/env.sh
    bash replay.sh
    python balance/score.py
    python balance/volume.py
    python balance/six.py
    python balance/diagram.py

task、guard、allocation の一列モデルでは、14反復の推論用係数とログを各NPZに保存した。他の反復の係数は同じディレクトリの steps/ 以下に、浮動小数点精度を保って分けた。再学習すると従来通り一つのNPZに格納される。再集計は両形式に対応する。

## 関連する研究記録

これまでの判断経緯をたどるための資料。初期の報告の結論は、その後の検証で見直している。各段階の実験条件や評価範囲は各PDFを参照。コードと保存モデルの再現対象は上記の位相移送の研究ノートである。

| 検討項目 | 報告書 |
|---|---|
| 軸対称平衡の役割 | [研究目的と基礎実験](reports/3D_Physics_Research.pdf) · [Ar連成モデル](reports/ArStudy.pdf) |
| 反転と駆動 | [制御条件](reports/ArControl.pdf) · [方位成分](reports/ArModes.pdf) |
| 2Dと3Dの相補性 | [物理評価回数](reports/ArComplement.pdf) · [未知の構造](reports/ArTransfer.pdf) |
| 背景の内部状態 | [9条件での密度](reports/ArState9.pdf) · [反転の位置と移動量](reports/ArPrior.pdf) |
| 2D条件の選定 | [計画の比較](reports/ArDesign9.pdf) · [条件一覧](reports/ArDesign9_conditions.csv) |

## 保存モデルの使用

展開先で以下を実行する。use.pyはNumPyのみで動く。推論時の3D方程式の求解や2D生成は不要。

    python use.py --test
    python use.py

例は以下のとおり。

    from use import predict
    x = [[11.5,30.65,3.02,.331,46.58,3.8]]
    y = predict(x, phi=45, plan='K4', aux='self', fields=True)
    print(y['C'].real, y['ne_m3'].shape)

入力順は電流A、主コイル高さmm、圧力Pa、壁係数、補助駆動の平均偏心mm、二列の半間隔mm。範囲は7.5〜15.5、26〜36、2.5〜3.5、0.22〜0.42、44.5〜49.5、0〜4。空間位相 phi は0、45、90のいずれか。各位相で別の係数。Cの実部が偏り J。fields=True では ne_m3、Te_eV、h_m3、r_m3 を条件数×12×18×32で返す。観測と方位密度の評価に限定し、全ての場の点ごとの精度は保証しない。

- plan='path' は反転を対象に0,45,90度で波数4,3,4までを保持。'K4' は各位相で4、'K2' は2。いずれも2D初期化と従来の係数更新上限を用いた。aux='self' は一列の3Dモデル自身が出した密度、'state' は9点補間の2D密度から二列の第4変数を計算する。
- plan='K6' では追加で aux='current' の対数電流、init='cold' の2Dなしの初期値、limit='coeff' のフーリエ係数上限を選べる。limit='state' は元の実空間の対数場で更新上限を適用。3D物理単独の指定は plan='K6', init='cold', aux='self' または 'current'。2Dを初期値だけに使うときは init='warm', aux='self' または 'current'。
- いずれも一列14回と二列差16回の保存モデル。allocation/ は追加の予算比較用で、use.py は上記既定反復のモデルを読む。

## 再現

Python 3.12、Linux、bash、sha256sumで試験。必要なライブラリを requirements.txt に記載した。図は Noto Sans CJK JP を利用。

    bash replay.sh
    bash rebuild.sh 3

replay.sh はハッシュ、保存した係数と参照の再集計、保存予測の照合、グラフ作成を行う。rebuild.sh は新しいサブフォルダを作成し、前回からの固定入力を残して今回の3D学習、定常連成の方位射影試験、Brent法による根探索をやり直す。引数は並列数。実行時間とメモリ消費が大きいため、再集計だけの場合は replay.sh を使用する。丸め差を許容した検査を行うが、環境差で収束の終点が変わる場合がある。CPU秒は負荷・並列度で変動する。配布時の検証ハッシュは外部の時刻認証ではない。

- base/ 以下の既存ソルバーと実装は従来の研究から引継ぎ。今回の処理経路は2つのシェルスクリプトにある。data/design.npz が3D入力、old.npz が従来9点の平衡場と補間係数、inputs/wold*.npz は再現照合する前回の学習結果。data/A.csv は前回の新規8配置、B.csv は旧10組。raw/v、rで始まるファイルに対応。参照は過去の結果を再利用しており、学習の教師や入力には使わない。選定済みの検証集合を使った再解析で、未知の試験結果を封印した追試ではない。
- base/operator_test.py で task/（係数上限）、base/guard.py で guard/（実空間上限）。w4等は一列の学習更新回数。initで始まる配列は二列差の出発点。base/limits.py が到達下限、base/evaluate.py が scores/scores.csv、trajectory.csv、cases.csv、cost.csv 等を作る。残差はその反復の更新前、誤差は更新後。訓練側でvの方式を分ける場合は共通部分の重複計算を省く。
- base/path_test.py は physics/ に22通りの駆動と各射影幅で計115解を保存。第4成分追加は補助半径70 mmの単位コイルの対応する方位係数を180ε倍した数値介入。波数3の振幅変更と区別する。base/roots_test.py は cross/ に別の18根。paths.py で scores/path.csv、orders.csv、root_error.csv 等にまとめた。path.csv の 0,45,90 は全方位解との差、even と odd は0度・90度の平均と半差。orders.csv の order_all と diag45_all は ε=0.02,0.04,0.06,0.08 の傾き。order と diag45 は0.02を除いた感度分析。根差はmA。正負と絶対値を区別する。
- base/sparse.py は sparse/ に方位上限を変えた係数を保存する。base/compare_all.py が scores/trunc.csv、trunc_cases.csv、trace.csv を集計。K=6に対する比較は元の係数上限に統一。K4を追加したため trace.csv は8通りの予測、合計7776件。higher.py では上部内側の規格化した密度の複素方位成分を raw/ の方位分布と比較する。spatial.csv の error は全電流・位相・配置を通じた成分ごとの相対二乗平均平方根誤差、amplitude は予測と参照のL2ノルムの比。
- base/allocation.py が追加の反復配分を検討する。coldの17反復係数のためだけに一列を再学習し、保存済み14反復の係数が一致することを確認した。学習に用いるのは報告した反復数までの処理のみ。探索実験全体の試行数と、各候補を単独で動かすときの仕事量を混同しない。
- scores 以下で miss は見逃し、false は誤検出の本数、I は対応した単根の絶対誤差平均、shift は対応する一列・二列の根の差の絶対誤差平均（mA）。個別事例のe0・e1・shiftは符号付き誤差、r0・r1・q0・q1は参照と予測の根（A）。caseは0起算。J,dJの誤差は100万倍。全評価の誤判定を必ず併読する。予測と参照で根を独立に抽出した。掃引の1 A区間中に複数根や接触根がない保証はない。
