# CrowdHumanでYOLO人物検出をファインチューニング

CrowdHumanのvbox（人物の見えている範囲）とhbox（頭部）を使い、YOLOをファインチューニングするColabノートブックです。1つのモデルで、`0: person`（vbox）と `1: head`（hbox）の2クラスを学習します。

[![Colabで開く](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pj-hoakari/yolo_person_finetuning_colab/blob/main/yolo_person_finetuning.ipynb)

GPU確認・Google Drive接続・2クラスのデータセット準備・事前学習モデル取得・学習・Driveへの自動保存・再開まで実装しています。セル1〜6を順番に実行してください。セル6の実行前にエポック数・画像サイズ・バッチサイズ・RUN_NAMEを設定してください。

データ準備では、Driveの `crowdhuman/raw/archives` の4個のZIPと `raw/annotations` のODGT注釈を使用し、`/content/crowdhuman_vbox_yolo_ignore_masked` に画像・YOLOラベル・`data.yaml`・集計JSONを作成します。元のtrain・val分割を維持します。既存のprepared tarは使用しません。注釈2ファイルと画像ZIP4個がDriveに無い場合は、セル3がHugging Faceのミラー（ミラー間で一致したサイズ・SHA-256で検証）から取得します。画像ZIPは合計約10.9GiBで、中断しても再実行で続きから取得します。注釈は公式のGoogle Driveも予備として使用します。Driveの空き容量が足りない場合は取得前に停止します。

`tag=person` と無視指定を確認し、vboxをperson、hboxをheadとして変換します。枠を画像内に収め、無効な枠を除外します。ignore人物・tag=maskはfbox（無効ならvbox・hbox）、ignore頭部はhboxをYOLOのLetterBoxと同じRGB `(114, 114, 114)` のグレーで塗りつぶし、ラベルからは従来どおり除外します。塗りつぶしは損失を無効化する処理やCrowdHuman公式評価とは異なります。詳細はノートブックのセル4を参照してください。

セル4の塗りつぶし・ラベル変換は初回だけ行い、処理済み画像・ラベル・設定・集計結果をDriveの `crowdhuman/prepared_ignore_masked/<設定のハッシュ>.zip` に自動保存します。同じ設定のローカルデータが完成していればそのまま使い、ランタイムをリセットした後はセル3〜4を実行すると処理済みZIPから復元します。既に完成した従来のローカルデータも再加工せずZIPに保存します。Driveには元データに加えて処理済みZIP分の空き容量が必要です。

処理済みZIPはJPEGを再圧縮せず格納し、サイズ・SHA-256を記録したJSONの保存が終わってから再利用します。復元時にもサイズ・SHA-256を確認します。前処理設定・注釈の内容・元画像ZIPのサイズや更新時刻が変わると別のZIPを使用します。初回処理では原画像の控えをローカルの `.original_images` に保持しますが、処理済みZIPには含めません。Driveの元画像・ZIPは変更しません。前処理設定を変える場合は別の空の `OUTPUT_DIR` と新しいRUN_NAMEを使用してください。

セル6は各エポック終了時に、学習モデル状態・EMA・オプティマイザーとAMP scaler（元のデータ型と値を維持）をDriveの `crowdhuman_vbox_ft/runs/<RUN_NAME>/epochs` に自動保存します。全ファイルのコピーとSHA-256確認後にだけ `latest.json` を更新し、再実行時はそのエポックの次から再開します。NaN/Inf検出や保存失敗時は停止して再開先を維持します。学習率・AMP・ウォームアップなどの設定は変更していません。既存の設定やデータと異なる場合は新しいRUN_NAMEを指定してください。正常終了時の成果物は `final` に保存します。旧形式のFP16チェックポイントで失われた精度は復元できません。

セル5はUltralytics `8.4.0` を導入し、`yolo26n.pt` をDriveの `crowdhuman_vbox_ft/weights` に保存します。保存済みの重みは再利用し、重みのハッシュと環境情報も記録します。

学習ログのアーカイブ・ダウンロードはセル7を実行してください。日時付きのCSV・学習設定（YAML/TXT）・最終/ベスト指標のJSONサマリー・図をZIPにまとめてダウンロードします。現在の `TRAINING.save_dir` を使用し、ランタイム再接続後はDriveの実験フォルダを参照します。重みは含めず、DriveへのZIP保存も行いません。ランタイムをリセットするとローカルのログは失われますが、Driveの正常保存分は取得できます。以前Driveに保存した実験のログを取得する場合は `DOWNLOAD_RUN_DIR` に保存先を指定してください。

セル8で学習済みの `best.pt` を使って検出精度を評価できます。人物・頭部ごとの適合率・再現率・AP50・AP50–95と、対象クラスの平均であるmAPを棒と数値で表示し、正解枠・予測枠の例と混同行列・PR曲線も表示します。FP32で評価し、結果のHTML・CSV・JSON・図を毎回別のColabローカルフォルダに保存します。セル7の実行は不要です。評価方法の図解は [評価ガイド](docs/evaluation-guide.html) をブラウザで開いて確認できます。

セル8は元の `yolo26n.pt` も同じ画像・画像サイズ・FP32・検出条件で評価し、人物の適合率・再現率・AP50・AP50–95と学習前後の差を比較表に表示します。比較元の重みはセル5の `PRETRAINED_PATH` を使い、必要なら `EVAL_PRETRAINED_WEIGHTS` で指定できます。元モデルには頭部クラスがないため、比較は人物のvboxに限定します。比較表のP/Rは各モデルの人物F1が最大になる信頼度で集計し、頭部も含む通常の評価欄のP/Rとは異なる場合があります。学習後モデルの曲線を再利用するため、推論は各モデル1回です。比較結果のHTML・CSV・JSONは `EVAL_RESULTS_DIR` に保存します。

セル8の初期設定は、学習中のモデル選択にも使用した既存valの再評価です。独立したテストには、未使用の画像とYOLO形式の正解ラベルを用意し、`EVAL_DATA_YAML` と `EVAL_SPLIT = "test"` を指定してください。各画像に同名のラベルTXTが必要で、物体がないと確認した画像は空のTXTを用意します。YAMLの分割指定は画像フォルダに対応します。画像一覧TXTやフォルダのリストには対応しません。再接続後はセル2〜5を順に実行し、`EVAL_RUN_DIR` をDriveの実験フォルダに指定してください。セル6の再実行は不要です。結果はリセット前に保存してください。

評価時のEMAモデルのFP16変換によるBatchNorm統計のオーバーフローを避けるため、評価にはFP32を使用します。保存時は再開用・最終推論用ともに型変換せず、元のデータ型と値を維持します。学習中のAMP・学習率・ウォームアップ設定は維持します。旧版で既にInfになったEMAは復元できないため、更新したセル6でTrainerを作り直し、正常な保存分または1エポック目から開始してください。

旧版の黒塗りを変更する場合はセル4を再実行してください。対応するグレーの処理済みZIPがあれば復元し、なければ原画像から再生成します。学習には新しいRUN_NAMEを使用してください。
