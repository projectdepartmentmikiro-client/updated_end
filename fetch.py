from googleapiclient.discovery import build
from google.oauth2 import service_account
import io
from googleapiclient.http import MediaIoBaseDownload

# Use your same credentials
SERVICE_ACCOUNT_FILE = (
    "C:\\Users\\LLED\\Documents\\cdews\\fetch\\sunny-tea-476405-j8-ca6296ccb506.json"
)
SCOPES = ["https://www.googleapis.com/auth/drive"]

credentials = service_account.Credentials.from_service_account_file(
    SERVICE_ACCOUNT_FILE, scopes=SCOPES
)
drive_service = build("drive", "v3", credentials=credentials)

# Correct folder ID (no double assignment)
FOLDER_ID = "1aGrxr_g3s5eYppgFkZ22_m5b9o95plc7"

# List files in that folder
results = (
    drive_service.files()
    .list(
        q=f"'{FOLDER_ID}' in parents",
        pageSize=10,
        fields="files(id, name, webViewLink)",
    )
    .execute()
)

files = results.get("files", [])

if not files:
    print("No files found in the folder.")
else:
    print("Files inside your Google Drive folder:")
    for f in files:
        print(f"📄 {f['name']} → {f['webViewLink']}")
