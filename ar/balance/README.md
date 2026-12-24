# 45度の複素応答から別の空間位相を予測する追加実験

リポジトリでは ar/ が作業ディレクトリ。base/ と balance/ は配置済み。依存は本体と同じ。報告書のp.12以降の数値と表紙の図はこの追加分を使う。すべて理論上の同一離散モデルの数値実験で、実機データはない。

## 利用
ar/ のコピーの直下で以下を実行する。

    source base/env.sh
    python balance/score.py
    python balance/volume.py
    python balance/six.py
    python balance/diagram.py

入力の列と単位は本体README.mdと同じ。任意の空間位相を度で渡す。45度以外の学習済み係数を使わずに予測できる。補助駆動を変えた相殺試験には適用しない。3D求解、入力条件での2D再計算ともに不要。

    import sys
    sys.path.insert(0,'balance')
    from phase import proj
    from six import forecast6
    q=[[11.5,30.90,3.07,0.326,46.65,3.65]]
    print(proj(q,63,'K4').real)  # 新配置で参照前に固定した予測方法
    fields=forecast6(q,63)       # 事後検証した全場の予測
    print(fields['ne_m3'].shape)

## 記録と再計算
forecast.md は実行順に追記した検証メモ。時刻認証・外部の事前登録はない。locked.csv は 45度K4で参照作成前に固定した予測で、元ファイルのSHA256は 1d59a0eccce26ff9d148b3319e062ec0a52105ab6ff4c16979337e011d136ed5 。新配置の21度・63度は既存の評価集合とは別で、近傍の一配置だけを試した。位相を除く連続変数は既存範囲の内挿。真の各点は定常方程式の収束解で、根は9電流点の線形補間。旧評価では追加の一点を使う。両者の差に注意。

- check.py は physics/ の従来の二つの波数3倍率のデータを外挿し、v=0.9395325766591649 で全方位解を12回計算する。test.csv。vは真の3Dデータを用いた機構検査専用で、以後の学習器にも参照にも流用しない。
- phase.py の proj は一つの位相から複素密度偏りを再構成する。fresh.py は元の駆動の新配置36点を求解。audit.py は後から同じ条件の45度18点を計算し、位相変換単独の誤差を測定する。score.py は旧集合の individual.csv と新配置の roots.csv、transfer.csv を生成。directK4/6 は位相別、K4/6 は45度のみ、same は45度のJをそのまま流用。path は45度のK3から全位相のJを予測。transfer は45度の収束解から各位相への位相変換だけのJ誤差で単位は百万分の一。individual の e と shift および roots/transfer の error は符号付きmA。
- fields.py は全場の評価用に一部の18点を再求解し、先の実部との一致を確認する。volume.npz の X は本体の対数変数。volume.py は全場と非対称成分の円筒体積重み付き相対L2誤差を計算。六つの組を位相ごとに連結してノルムを取る。fieldscore.csv と six.csv で single は学習解からの再構成、solved は収束した45度からの再構成、reuse は45度の出力をそのまま流用、truncate と truncate4 は目標の参照自体を波数4で打ち切った対照。K4では物理量の波数4までを使う。six.py はK4評価後の追加探索。45度のK6の係数を用い、物理量を波数6まで再構成。m5は主位相のみ、m6は0と2。体積全体と各セルの相対誤差を混同しない。

原本を維持するため、物理計算は展開したコピーの base/ に移動して次の順で実行する。新しい連成計算は前回規模の数分を要する場合がある。

    source ./env.sh
    python ../balance/check.py
    python ../balance/phase.py
    python ../balance/fresh.py
    python ../balance/audit.py
    python ../balance/fields.py

その後、上の再集計を実行する。CPU時間や収束点の最下位桁は環境で変化する。新たな位相特性を持つ駆動では一位相再構成の妥当性を一から調べる必要がある。

## 追加駆動での反例

[波数4の試験手順](counter.md)と[数値表](fourth_summary.csv)も参照。
