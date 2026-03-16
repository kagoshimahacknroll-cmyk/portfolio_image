import cv2

# 顔検出のためのHaarカスケード分類器を読み込む
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# テストしたい画像ファイルのパスを指定してください
# 例: 'sample_data/california_housing_train.csv' のような既存のファイルを使用するか、画像をアップロードしてパスを指定します
image_path = '/content/drive/MyDrive/IT的なこと/faceninsho/model_14.png' # ここを実際の画像ファイルのパスに置き換えてください

# 画像を読み込む
img = cv2.imread(image_path)

# 画像が正常に読み込まれたかを確認
if img is None:
    print(f"Error: Could not load image from {image_path}")
else:
    # グレースケールに変換
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 顔検出
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    # 顔を矩形で囲む
    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)

    # 結果を表示
    # Colabではcv2.imshowは直接使えないため、matplotlibを使って表示します
    from google.colab.patches import cv2_imshow
    cv2_imshow(img)

    print(f"Detected {len(faces)} face(s).")
