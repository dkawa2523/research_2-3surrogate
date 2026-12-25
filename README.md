# research_2-3surrogate

## Codexで続ける Ar の2D平衡と未知3D応答の研究（2026年12月26日）

[セットアップと実行手順](ar/transfer/README.md) · [次の検証依頼](ar/transfer/CODEX_START.md) · [研究構想 A〜F](ar/transfer/docs/Ar3D_Research_Questions.pdf) · [平衡診断の報告](ar/transfer/docs/Ar9_Equilibrium.pdf)

このブランチの作業先は **`ar/transfer/`**。2D計算は既存9条件に固定し、未知の壁・コイル配置で生じる3D分布の変化を予測する。2D平衡のどの情報が効くか（A）、その効果が3Dに届く経路（D）を調べ、低次統計の等しい壁の違い（E）で判定する。既存モデルと探索計算の再現手順を収録した。新しい全連成残差の学習と未見構造での判定はこれから行う。

```bash
cd ar/transfer
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r arprinciple/requirements.txt
bash run.sh check
```

## Arプラズマの非線形な3D応答と電子密度の偏りの反転（2026年12月25日）

[検証報告書](ar/response/Ar3D_Response.pdf) · [モデルと再現手順](ar/response/README.md) · [追加8系列の比較](ar/response/results/new_summary.csv) · [単独要因の検証](ar/response/results/intervention.csv)

既存の軸対称2D平衡9条件の範囲で、3D教師を使わずに密度の偏りを予測した。中心平衡から三次までの応答を求め、連成残差から四・五次の項を選択した。追加8系列で非線形成分の平均絶対誤差は0.0103ポイント。物理残差のみの三次学習は0.0703、混合四次を加えた古典法は0.0437ポイントだった。比較には共通の計算予算上限を使用し、実行時間は手法ごとに異なる。

反転した1系列の単独要因の計算で、下面損失の非線形応答が偏りの向きを変えることを確認した。定常の縮約Arモデルでの結果であり、実機への適用や2Dの9解すべての必要性は未確認。初期案の失敗、事後対照、検証用の3D参照解144件も収録した。

```bash
cd ar/response
sha256sum --quiet -c SHA256SUMS
python restore.py
sha256sum --quiet -c prior.sha256 extra.sha256 new.sha256 driver.sha256
```

## 前回の研究計画（2026年12月25日時点の記録）

[研究の目的・制約](ar/3D_Research_Charter.md) · [複数物理場による作用素学習の仮説・比較・終了条件](ar/Ar_Multi2D.md)

軸対称2Dの内部場を教師として、未知の3D構造に対する連成作用素の学習をどこまで改善できるかを調べる。Arは既存の9条件に固定し、3D収束解は評価専用とする。推論時に構造ごとの求解や再学習は行わない。

次の検証は、RF誘導加熱と伝熱の双方向連成で、電場振幅と複素電場の教師効果を含む4群を同一総費用で比較する。**未実施**。7＋5回法の改良は終了した。以下は過去の検証と再現手順。

## Arプラズマの2D平衡と3D非対称応答

[位相移送の研究報告書](ar/reports/ArPrinciple.pdf) · [検証方法と研究記録](ar/README.md) · [45°から別の位相を予測する](ar/balance/README.md) · [研究の目的](ar/3D_Research_Charter.md)

9条件の軸対称平衡を学習の初期化に使い、3Dの連成方程式から非対称応答を学ぶ。特定の駆動構成で、45°の複素応答からほかの空間位相の電子密度、電子温度、励起種密度と反転電流を推定する。3D教師解は検証用で、推論時に2D・3Dの求解は不要。実機での検証は含まない。

新配置の21°と63°で一列・二列の4反転を検出した。二列化による移動量の誤差は1 mA未満だが、63°の反転電流には約0.35 Aのずれがある。新配置は一組で、駆動を変えると位相変換が破綻する[反例](ar/balance/counter.md)も収録した。

保存したモデルの予測を照合するにはリポジトリのルートから実行する。

    python -m pip install -r ar/requirements.txt
    python ar/use.py --test

## 電磁気と流体の検証

外部コイルと吸収層を分離したモデルで、軸対称の記録に現れない物性の影響を調べる。局所吸収電力を予測するための電流成分と計算時間を比較し、円環流路の速度・流量についても検証した。すべて無次元の合成問題で、実機計測・プラズマ連成の結果は含まない。

| 研究段階 | 結果 | 再現手順 |
|---|---|---|
| 第22版　外部コイルと流体 | [詳細](em22/EM22_Final.md) · [図付き要約](em22/EM22_Brief.pdf) | [電磁気](em22/README.md) · [3次元流体](em22/flow3/README.md) · [断面流れ](em22/fluid/README.md) |
| 第21版　観測の選択と計算の省略 | [詳細](em21/EM21_Observation_and_Computation.md) · [図付き要約](em21/EM21_Brief.pdf) | [第21版の手順](em21/README.md) |
| 第20版　局所電力と予測限界 | [詳細](em20/EM_Local_Power.md) · [次段階の検証計画](em20/EM_Verification_Plan.md) | [第20版の手順](em20/README.md) |

各版の再現に必要なコード、予測記録、採点結果を版ごとに収録した。付属のハッシュはファイルの整合検査に使う。再計算時は結果を上書きするので作業用のコピーを使う。

第22版の保存済みの判定と件数をリポジトリ直下から確認する。

    python -m pip install -r em22/requirements.txt
    python em22/verify.py

## 伝熱と反応拡散の検証

**軸対称2Dから3Dへ　伝熱の到達点と反応拡散の予測限界**

[図付きの研究ノート](Heat_RD_Predictability.md) · [PDF版](Heat_RD_Predictability.pdf) · [伝熱の比較条件](heat/README.md)

1件の軸対称計算から、面内の形状と発熱・生成位置を変えた3D分布をどこまで予測できるかを検証する。伝熱では精度と計算時間、反応拡散では同じ観測と整合する物性の違いから生じる予測誤差の下限を扱う。

実験は無次元の生成問題を使用する。以下のコマンドはリポジトリのルートから実行する。生成スクリプトは同名のデータを置換するので、数値を突合する場合は別の作業ディレクトリを使う。

## 最短の検算

Python 3.12、NumPy、SciPy、pandas、Matplotlib を使用。バージョンは v14/pack/requirements.txt を参照。図の日本語は Noto Sans CJK JP を使用。計算と集計にはフォント不要。数値ライブラリの1スレッド指定を各入口で設定する。必要に応じて仮想環境で実行する。

    python -m pip install -r v14/pack/requirements.txt
    python verify.py

verify.py は配布データの整合、主結果、候補固定時のハッシュを照合する。独立の再実験をするには次の各スクリプトを実行する。推定のためのデータと評価のための3D参照を分けている。ハッシュはファイル整合の確認であり、第三者による事前登録ではない。

## 伝熱

    python heat/compare15.py v14/pack
    python heat/fast15.py v14/pack

詳細は heat/README.md。前回の20物性を再利用した比較である。v14 には元の計算スクリプトと、この比較及び報告書で参照した前回の結果を抜粋した。前回の全実験用のデータは含めない。実行に必要な生成コードは同梱。過去の異方性の反例は v14/extra/spatial_checks.json と verify_spatial.py、反復収束は v14/pack/data/integral_cg.csv、局所法比較は robust_stats.csv。今回の計時は heat/fast_timing.csv。時刻、ハードウェア、負荷により速度は変わる。

## 反応拡散

    cd rd
    python design.py
    python upper.py
    python score.py
    python audit.py
    python storage.py
    python stream.py
    python constrained.py
    python figs.py
    cd ..
    python verify.py

- model.py が半径96セルと32深さの生成器・応答計算を定義する。design.py は3D出力を使わず二つの物理系を探索し、候補と観測誤差と平均成分の下限を固定する。upper.py は2成分・一様励起の相対上限を計算する。
- score.py はその後の3D評価。5種の入力条件のうち3つは同じ矩形。mask は351セル。一定・対照・偏心・斜め帯・穴と切欠きでの偏心を区別した。直交変換後のユークリッドノルムは物理空間の等面積セルのノルムに対応する。audit.py は実際に打ち切った2D解と整合する候補の試験と、3D疎行列での独立検査。
- storage.py は最初の24物性での探索的な半精度・単精度・倍精度比較。次の実験の設定選択用。stream.py は新規24物性での主要比較。prospective.txt に条件を記載。constrained.py は全場の収支最小二乗に物性の上下限も与えた追加対照。figs.py は報告書の4図を作る。
- 記録された CSV の誤差、下限、上限は比率。表の百分率は100倍。d が公称反応強度、tol が CG の打切り条件、tol=0 は直接解。eps は field の許容相対半径。b または depth の 0、16、31 が生成面。seed は同じ d 群内での物性識別子。
- data/pre.csv の pair は data/pairs.npy の行番号。形状は (1080, 2, 95)、末尾の軸は順に c 31個、k 32個、a 32個。kind=two は2成分のみ一致、all は全場の許容相対差、float16 と float32 は全セルの丸め一致。actual は丸め前の全場相対差。predicted は一様入力での二点下限。finite-all では中心の物性を利用して候補を構成する。これを未知の観測からの汎用推定器と解釈しない。
- data/box.csv の peak は生成面でのスカラー下限、radius は絶対誤差の半径、upper は各座標別の簡易相対上限。報告書のより鋭い上限は data/cert.csv の ub。data/output.csv.gz の bound は事前下限、verified は同一候補対を3Dで評価した二点下限、surface と source は観測する面を限定した二点下限。これらは手法の実測誤差ではない。
- data/stream.csv.gz の err は予測器の実測相対誤差。inf は非正・非有限係数による失敗で成功率の分母に含める。hit は 1% 未満。inside は量子化後も事前範囲内であるかの別診断。bounded.csv では量子化前にだけ制約を課す。third と flux はそれぞれ濃度3列と濃度2列＋面流束、early は係数を先に計算、late は列を先に量子化、material は真の係数を直接保存する対照。全場 LS は残差を濃度の元の面積重みで最小化し、スカラーの振幅が弱いモードで無理に割らない。
- 192 B は係数または観測の固定長ペイロード。共通の格子、ソース、規格化、入出力 API、モデル識別子は含めない。stream の encode_us と decode_us は内部診断。流束作成や固有分解を含む総費用評価用ではない。3D合成は同じ分離解であり、3Dを無計算で予測したという主張ではない。
- 数値環境で丸め境界、線形計画、速度に差が出る場合がある。logs は作成時の統計値。2成分の一致は浮動小数点の許容差で検査した。照合ハッシュには対応コードとバイナリの出力が含まれるので、改行やファイルを変更した場合は design.py から再生成する。
