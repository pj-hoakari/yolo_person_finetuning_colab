# CrowdHumanでYOLO人物検出をファインチューニング

CrowdHumanのvbox（人物の見えている範囲）とhbox（頭部）を使い、YOLOをファインチューニングするColabノートブックです。1つのモデルで、`0: person`（vbox）と `1: head`（hbox）の2クラスを学習します。

[![Colabで開く](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pj-hoakari/yolo_person_finetuning_colab/blob/main/yolo_person_finetuning.ipynb)

GPU確認・Google Drive接続・2クラスのデータセット準備・事前学習モデル取得・学習・Driveへの自動保存・再開まで実装しています。セル1〜6を順番に実行してください。セル6の実行前にエポック数・画像サイズ・バッチサイズ・RUN_NAMEと `common_args` を設定してください。

データ準備では、Driveの `crowdhuman/raw/archives` の4個のZIPと `raw/annotations` のODGT注釈を使用し、`/content/crowdhuman_vbox_yolo_ignore_aware` に画像・YOLOラベル・ignore枠・`data.yaml`・集計JSONを作成します。元のtrain・val分割を維持します。既存のprepared tarは使用しません。注釈2ファイルと画像ZIP4個がDriveに無い場合は、セル3がHugging Faceのミラー（ミラー間で一致したサイズ・SHA-256で検証）から取得します。画像ZIPは合計約10.9GiBで、中断しても再実行で続きから取得します。注釈は公式のGoogle Driveも予備として使用します。Driveの空き容量が足りない場合は取得前に停止します。

`tag=person` と無視指定を確認し、vboxをperson、hboxをheadとして変換します。枠を画像内に収め、無効な枠を除外します。ignore人物・tag=maskのfbox（無効ならvbox・hbox）、ignore頭部のhboxを塗りつぶし候補とし、有効な人物のvbox・頭部のhboxを保護して、重ならない画素だけをRGB `(114, 114, 114)` のグレーで塗ります。保護枠内のignore領域は画像に残ります。ラベルに採用する枠と保護する枠は同じ判定を使い、ignoreラベルは従来どおり除外します。塗りつぶしは損失を無効化する処理やCrowdHuman公式評価とは異なります。詳細はノートブックのセル4を参照してください。

ignore枠は `ignore/train`・`ignore/val` のTXTにも保存し、ZIPへの保存と復元の対象にします。セル5で定義する専用Datasetが正解枠と同じ拡大縮小・反転・mosaicを適用し、モデルへの入力前に正解と分離します。学習ではignore領域内のアンカーの負例分類損失だけを除外し、正例の損失は残します。人物ignoreは人物・頭部の両方、頭部ignoreは頭部だけに適用します。評価では、正解とIoU 0.5以上で対応した検出を優先し、それ以外で同じ対象クラスのignore枠が検出枠の面積の半分を超えて覆う場合に集計から除外します。CrowdHuman公式評価との一致を保証するものではありません。

セル4の塗りつぶし・ラベル変換は前処理設定ごとに初回だけ行い、処理済み画像・ラベル・設定・集計結果をDriveの `crowdhuman/prepared_ignore_masked/<設定のハッシュ>.zip` に自動保存します。同じ設定のローカルデータが完成していればそのまま使い、ランタイムをリセットした後はセル3〜4を実行すると処理済みZIPから復元します。同じ設定で完成したローカルデータは、再加工せずZIPに保存します。Driveには元データに加えて処理済みZIP分の空き容量が必要です。

処理済みZIPはJPEGを再圧縮せず格納し、サイズ・SHA-256を記録したJSONの保存が終わってから再利用します。復元時にもサイズ・SHA-256を確認します。前処理設定・注釈の内容・元画像ZIPのサイズや更新時刻が変わると別のZIPを使用します。初回処理では原画像の控えをローカルの `.original_images` に保持しますが、処理済みZIPには含めません。Driveの元画像・ZIPは変更しません。前処理設定を変える場合は別の空の `OUTPUT_DIR` と新しいRUN_NAMEを使用してください。

セル6は各エポック終了時に、学習モデル状態・EMA・オプティマイザーとAMP scaler（元のデータ型と値を維持）をDriveの `crowdhuman_vbox_ft/runs/<RUN_NAME>/epochs` に自動保存します。全ファイルのコピーとSHA-256確認後にだけ `latest.json` を更新し、再実行時はそのエポックの次から再開します。YOLO26の損失の配分は保存済みエポック数から復元し、早期終了の最良値とエポックも引き継ぎます。早期終了済みの実験は再学習しません。新しい保存が確定した後、同じ実験の正常保存分を直近2回分に整理します。各保存分には過去のベスト重みと全エポックのCSVが含まれます。NaN/Inf検出や保存失敗時は停止して再開先を維持します。既存の設定やデータと異なる場合は新しいRUN_NAMEを指定してください。正常終了時の成果物は `final` に保存します。学習終了後、評価や最終保存の途中で中断した場合は、セル6の再実行で学習せずに評価と最終保存をやり直します。旧形式のFP16チェックポイントで失われた精度は復元できません。

セル6は学習の開始・失敗・完了をDiscord Webhookへ通知できます。Webhook URLはColabのシークレット `DISCORD_WEBHOOK_URL`（推奨、ノートブックへのアクセスを許可）、環境変数 `DISCORD_WEBHOOK_URL`、Driveの `crowdhuman_vbox_ft/discord_webhook.txt` の順に読みます。通知には、RUN_NAME、回すエポック数と主要パラメーター、現在の進捗、人物・頭部のAP50–95、コミットハッシュとメッセージ、実行インスタンス（GPU名・VRAM・CPU・RAM・Python/torch/CUDA/Ultralyticsのバージョン）、Driveの保存先、失敗時の例外と発生箇所を含めます。コミットは `SOURCE_COMMIT` で固定でき、未指定なら実行ディレクトリのgit、GitHub APIの順に取得します（レート制限を避けるには `GITHUB_TOKEN` シークレットを使用）。同じ情報は実験フォルダの `run_metadata.json` にも保存し、再開設定のハッシュには含めません。通知の送信に失敗しても学習は停止しません。無効にする場合は `DISCORD_NOTIFY=False` にします。Webhook URLはリポジトリやノートブックへ直接書かないでください。

セル6で「別設定の保存先です」と出る場合は、表示される不一致項目の「保存済み」と「今回」を確認してください。ファイル名や `RUN_NAME` が同じでも、エポック数・バッチサイズなどの学習設定、データの設定・YAML、事前学習重みが異なると再開できません。`dataset_config_sha256`・`data_yaml_sha256`・`pretrained_sha256` は、それぞれデータの設定・YAML・事前学習重みのハッシュです。続きから再開する場合は前回の設定とファイルを使用し、設定を変えて新規学習する場合は新しい `RUN_NAME` を指定してください。「管理ファイルがありません」と出る場合は、そのフォルダをこのセルの再開先として確認できません。既存の重みや管理ファイルを削除せず、新規学習には別の `RUN_NAME` を使用してください。

セル6の `common_args` は[参考ノートブック](https://github.com/KasumiMercury/yolo_person_finetuning_colab/blob/main/yolo_person_finetuning.ipynb)を参考に、100エポック・画像サイズ640・バッチ32・workers=8・device=0・AMP有効を初期値にしています。分類損失の重みは `cls=0.75` に設定し、`mosaic=0.5`、`scale=0.3`、`patience=10`、`cos_lr=True`、`close_mosaic=10`、`shear=0.0`、`perspective=0.0` も指定します。mosaicの適用確率は50%で、最後の10エポックは無効にします。ただし、人物・頭部の2クラスを維持するため `single_cls=False` とし、Trueへの変更はエラーにします。`data`・`project`・`name`・`exist_ok` は既存のデータ・保存先の設定から指定します。AdamWの初期学習率は0.001とし、`warmup_bias_lr=0.0` を明示して全パラメーター群を0からウォームアップします。

画像キャッシュは `cache=False` に固定し、セル4の処理済みJPEGとラベルを使って学習します。セル6の設定確認後、ローカルの `images/train`・`images/val` にあるJPEGと同名の `.npy` を削除し、新しい `.npy` は作成しません。画像・ラベルやセル4のDrive上の処理済みZIPは変更しません。旧保存分もキャッシュ以外の設定が同じなら、同じ `RUN_NAME` でキャッシュを無効にして再開できます。再開先の検証に使う保存済み設定とハッシュは維持し、実際の実行設定は `args.yaml` とチェックポイントに記録します。

2クラス化ではCOCOモデルの分類側の中間層と人物の出力行を引き継ぎ、頭部の出力行だけを新規に初期化します。`best.pt` と早期終了は人物単独のAP50–95で選び、人物・頭部それぞれのAP50–95をCSVにも記録します。ログZIPのbestも人物の列を優先します。学習・評価ともに検出ヘッド内部の上限を1000件にそろえます。旧設定とはモデル構造・前処理・評価条件が異なるため、セル3〜6を再実行してください。初期値は新しい `OUTPUT_DIR=/content/crowdhuman_vbox_yolo_ignore_aware` と `RUN_NAME=yolo26n_person_head_v13` です。旧データや旧runは上書きせず、旧runの途中保存からの継続は拒否します。旧設定で低下した精度の回復は保証できません。

セル5はUltralytics `8.4.0` を導入し、`yolo26n.pt` をDriveの `crowdhuman_vbox_ft/weights` に保存します。保存済みの重みは再利用し、重みのハッシュと環境情報も記録します。

学習ログのアーカイブ・ダウンロードはセル7を実行してください。日時付きのCSV・学習設定（YAML/TXT）・最終/ベスト指標のJSONサマリー・図をZIPにまとめてダウンロードします。現在の `TRAINING.save_dir` を使用し、ランタイム再接続後はDriveの実験フォルダを参照します。重みは含めず、DriveへのZIP保存も行いません。ランタイムをリセットするとローカルのログは失われますが、Driveの正常保存分は取得できます。以前Driveに保存した実験のログを取得する場合は `DOWNLOAD_RUN_DIR` に保存先を指定してください。

セル8で学習済みの `best.pt` を使って検出精度を評価できます。人物・頭部ごとの適合率・再現率・AP50・AP50–95と、対象クラスの平均であるmAPを棒と数値で表示し、正解枠・予測枠の例と混同行列・PR曲線も表示します。FP32で評価し、結果のHTML・CSV・JSON・図を毎回別のColabローカルフォルダに保存します。セル7の実行は不要です。評価方法の図解は [評価ガイド](docs/evaluation-guide.html) をブラウザで開いて確認できます。

セル8は元の `yolo26n.pt` も同じ画像・画像サイズ・FP32・検出条件で評価し、人物の適合率・再現率・AP50・AP50–95と学習前後の差を比較表に表示します。比較元の重みはセル5の `PRETRAINED_PATH` を使い、必要なら `EVAL_PRETRAINED_WEIGHTS` で指定できます。元モデルには頭部クラスがないため、比較は人物のvboxに限定します。比較表のP/Rは各モデルの人物F1が最大になる信頼度で集計し、頭部も含む通常の評価欄のP/Rとは異なる場合があります。学習後モデルの曲線を再利用するため、推論は各モデル1回です。比較結果のHTML・CSV・JSONは `EVAL_RESULTS_DIR` に保存します。

セル8の初期設定は、学習中のモデル選択にも使用した既存valの再評価です。独立したテストには、未使用の画像とYOLO形式の正解ラベルを用意し、`EVAL_DATA_YAML` と `EVAL_SPLIT = "test"` を指定してください。各画像に同名のラベルTXTが必要で、物体がないと確認した画像は空のTXTを用意します。YAMLの分割指定は画像フォルダに対応します。画像一覧TXTやフォルダのリストには対応しません。再接続後はセル2〜5を順に実行し、`EVAL_RUN_DIR` をDriveの実験フォルダに指定してください。セル6の再実行は不要です。結果はリセット前に保存してください。

評価時のEMAモデルのFP16変換によるBatchNorm統計のオーバーフローを避けるため、評価にはFP32を使用します。保存時は再開用・最終推論用ともに型変換せず、元のデータ型と値を維持します。学習中のAMPは維持し、ウォームアップの開始学習率は0に修正しています。旧版で既にInfになったEMAは復元できないため、新しいRUN_NAMEで事前学習重みから開始してください。

ignore枠のTXTがない旧データは、新形式のデータとして再利用しません。セル3で新しい空のOUTPUT_DIRを指定し、セル4で元画像ZIPから作り直してください。対応する新形式の処理済みZIPがあれば復元します。学習には新しいRUN_NAMEを使用してください。

検証には `python tests/verify_ignore_masking.py`、`python tests/verify_training_cell.py`、`python tests/verify_evaluation_cell.py` を使用します。Ultralytics 8.4.0を導入した環境では `python tests/verify_crowdhuman_training.py` で、合成画像を使った実モデルの学習・保存・再開・最終評価も確認できます。実データでの精度改善を測定するテストではありません。
