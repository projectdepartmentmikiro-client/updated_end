!pip install flask pyngrok roboflow opencv-python pandas sqlalchemy requests google-api-python-client google-auth-httplib2 google-auth-oauthlib > /dev/null

import os, json, cv2, numpy as np, requests, pathlib, sqlite3, pandas as pd
from flask import Flask, request, jsonify
from pyngrok import ngrok
from roboflow import Roboflow
from datetime import datetime
from werkzeug.utils import secure_filename
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from google.oauth2 import service_account

# ---------------- Constants ----------------
DEVICE_CODE = "IOLT-00001"
WEBHOOK_URL = "https://end-g4lm.onrender.com/api/upload_results"

BASE_DIR = "/content"
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
DB_DIR = os.path.join(BASE_DIR, "database")
DRIVE_FOLDER_ID = "YOUR_DRIVE_FOLDER_ID"  # <-- replace with your folder ID

# Make sure directories exist
for p in [UPLOAD_DIR, RESULTS_DIR, DB_DIR]:
    pathlib.Path(p).mkdir(parents=True, exist_ok=True)

DB_PATH = os.path.join(DB_DIR, "egg_results.db")
CSV_PATH = os.path.join(DB_DIR, "egg_results.csv")

# ---------------- Flask + ngrok ----------------
app = Flask(__name__)
public_tunnel = ngrok.connect(5000)
public_url = public_tunnel.public_url

# ---------------- Roboflow Model ----------------
rf = Roboflow(api_key="wKgfqYQvBCHPuxftcOxP")
project = rf.workspace("cheah-ui-zhe").project("pdi-imbge")
model = project.version(3).model

# ---------------- SQLite Database ----------------
conn = sqlite3.connect(DB_PATH, check_same_thread=False)
cursor = conn.cursor()
cursor.execute("""
CREATE TABLE IF NOT EXISTS results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT,
    device_code TEXT,
    image_path TEXT,
    binary_image_path TEXT,
    annotated_image_path TEXT,
    egg_count INTEGER,
    bounding_boxes TEXT
)
""")
conn.commit()

# ---------------- Google Drive Service ----------------
SERVICE_ACCOUNT_FILE = "/content/sunny-tea-476405-j8-ca6296ccb506.json"
SCOPES = ['https://www.googleapis.com/auth/drive']
credentials = service_account.Credentials.from_service_account_file(
    SERVICE_ACCOUNT_FILE, scopes=SCOPES)
drive_service = build('drive', 'v3', credentials=credentials)

def upload_to_drive(filepath, folder_id=DRIVE_FOLDER_ID):
    filename = os.path.basename(filepath)
    file_metadata = {'name': filename, 'parents':[folder_id]}
    media = MediaFileUpload(filepath, resumable=True)
    file = drive_service.files().create(
        body=file_metadata,
        media_body=media,
        fields='id'
    ).execute()
    # make file public
    drive_service.permissions().create(
        fileId=file['id'],
        body={'role': 'reader', 'type': 'anyone'}
    ).execute()
    return f"https://drive.google.com/uc?id={file['id']}"

# ---------------- Image processing helpers ----------------
def make_binary(image_path):
    img = cv2.imread(image_path)
    if img is None: return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
    proc = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel, iterations=2)
    proc = cv2.morphologyEx(proc, cv2.MORPH_CLOSE, kernel, iterations=1)
    out_path = os.path.join(RESULTS_DIR, os.path.basename(image_path).replace(".jpg","_binary.jpg"))
    cv2.imwrite(out_path, proc)
    return out_path

def nms_from_preds(preds, conf_th=0.35, iou_th=0.4):
    boxes, scores, meta = [], [], []
    for p in preds:
        conf = float(p.get("confidence", 0))
        if conf < conf_th: continue
        cx, cy, w, h = map(float, (p['x'], p['y'], p['width'], p['height']))
        x = int(cx - w/2)
        y = int(cy - h/2)
        boxes.append([x, y, int(w), int(h)])
        scores.append(conf)
        meta.append({"x1":x,"y1":y,"x2":x+int(w),"y2":y+int(h),"confidence":conf})
    if not boxes: return []
    idxs = cv2.dnn.NMSBoxes(boxes, scores, conf_th, iou_th)
    if len(idxs) == 0: return []
    if isinstance(idxs, np.ndarray): idxs = idxs.flatten().tolist()
    return [meta[i] for i in idxs if i < len(meta)]

def contour_candidates(binary_path):
    img = cv2.imread(binary_path, cv2.IMREAD_GRAYSCALE)
    if img is None: return []
    contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for c in contours:
        a = cv2.contourArea(c)
        if a < 8: continue
        x,y,w,h = cv2.boundingRect(c)
        candidates.append({"x1":x,"y1":y,"x2":x+w,"y2":y+h})
    return candidates

def annotate_image(img_path, boxes):
    img = cv2.imread(img_path)
    if img is None: return None
    for b in boxes:
        x1,y1,x2,y2 = map(int, [b['x1'],b['y1'],b['x2'],b['y2']])
        cv2.rectangle(img,(x1,y1),(x2,y2),(0,0,255),2)
        cv2.putText(img,"egg",(x1,y1-5),cv2.FONT_HERSHEY_SIMPLEX,0.4,(255,255,255),1)
    out_path = os.path.join(RESULTS_DIR, os.path.basename(img_path).replace(".jpg","_annotated.jpg"))
    cv2.imwrite(out_path,img)
    return out_path

# ---------------- Flask Routes ----------------
@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files["file"]
    filename = secure_filename(file.filename)
    upload_path = os.path.join(UPLOAD_DIR, filename)
    file.save(upload_path)

    # Process images
    binary_path = make_binary(upload_path)
    preds = model.predict(upload_path).json().get("predictions", [])
    model_boxes = nms_from_preds(preds)
    contour_boxes = contour_candidates(binary_path)
    merged_boxes = model_boxes + contour_boxes
    annotated_path = annotate_image(upload_path, merged_boxes)
    egg_count = len(merged_boxes)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Save to DB
    cursor.execute("""
    INSERT INTO results (timestamp, device_code, image_path, binary_image_path, annotated_image_path, egg_count, bounding_boxes)
    VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (timestamp, DEVICE_CODE, upload_path, binary_path, annotated_path, egg_count, json.dumps(merged_boxes)))
    conn.commit()
    df = pd.read_sql_query("SELECT * FROM results", conn)
    df.to_csv(CSV_PATH, index=False)

    # Upload to Drive and share publicly
    image_url = upload_to_drive(upload_path)
    binary_url = upload_to_drive(binary_path) if binary_path else None
    annotated_url = upload_to_drive(annotated_path)

    # Optional webhook
    payload = {
        "timestamp": timestamp,
        "device_code": DEVICE_CODE,
        "egg_count": egg_count,
        "image_url": image_url,
        "binary_image_url": binary_url,
        "annotated_image_url": annotated_url,
        "bounding_boxes": merged_boxes
    }
    try:
        requests.post(WEBHOOK_URL, json=payload, timeout=10)
    except:
        pass

    return jsonify(payload)

@app.route("/")
def home():
    return jsonify({
        "message": "CDEWS Egg Detection API is running!",
        "predict_endpoint": f"{public_url}/predict"
    })

# ---------------- Run Flask ----------------
app.run(host="0.0.0.0", port=5000)
