import os
import requests
from flask import Flask, request, jsonify
import google.generativeai as genai
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.vectorstores import FAISS

app = Flask(__name__)

# Lấy cấu hình từ Render
ZALO_BOT_TOKEN = os.environ.get("ZALO_BOT_TOKEN")
# Langchain bắt buộc biến môi trường phải tên là GOOGLE_API_KEY
os.environ["GOOGLE_API_KEY"] = os.environ.get("GEMINI_API_KEY") 

genai.configure(api_key=os.environ.get("GEMINI_API_KEY"))
model = genai.GenerativeModel('gemini-1.5-flash')

# --- KHỞI ĐỘNG VECTOR DATABASE ---
print("Đang nạp cơ sở dữ liệu nội bộ...")
embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
# Đọc thư mục dữ liệu đã tạo từ bước 2
# allow_dangerous_deserialization=True là bắt buộc để nạp file của FAISS
vector_db = FAISS.load_local("thu_muc_du_lieu_faiss", embeddings, allow_dangerous_deserialization=True)

def send_zalo_message(chat_id, text):
    url = f"https://bot-api.zaloplatforms.com/bot{ZALO_BOT_TOKEN}/sendMessage"
    payload = {"chat_id": chat_id, "text": text}
    headers = {"Content-Type": "application/json"}
    requests.post(url, json=payload, headers=headers)

@app.route('/webhook', methods=['POST'])
def zalo_webhook():
    data = request.json
    
    if "message" in data and "text" in data["message"]:
        chat_id = data["message"]["chat"]["id"]
        user_query = data["message"]["text"]
        
        # 1. TÌM KIẾM DỮ LIỆU LIÊN QUAN TRONG FAISS
        # Chỉ lấy 4 đoạn văn bản (chunks) giống với câu hỏi nhất
        cac_doan_lien_quan = vector_db.similarity_search(user_query, k=4)
        
        # Ghép 4 đoạn đó thành 1 đoạn văn bản duy nhất
        noi_dung_trich_xuat = "\n\n".join([doc.page_content for doc in cac_doan_lien_quan])
        
        # 2. ĐƯA CHO AI ĐỌC VÀ TRẢ LỜI
        prompt = f"""Bạn là trợ lý kỹ thuật. Dựa vào các đoạn trích xuất từ tài liệu nội bộ dưới đây:
        ---
        {noi_dung_trich_xuat}
        ---
        Hãy trả lời câu hỏi: {user_query}. 
        Nếu các đoạn trích xuất trên không chứa thông tin để trả lời, hãy nói 'Tôi không tìm thấy thông tin này trong 2 file tài liệu nội bộ'."""
        
        try:
            response = model.generate_content(prompt)
            bot_reply = response.text
        except Exception as e:
            print(f"Lỗi AI: {e}")
            bot_reply = "Hệ thống đang quá tải, vui lòng thử lại sau."
            
        send_zalo_message(chat_id, bot_reply)
        
    return jsonify({"status": "ok"}), 200

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.environ.get("PORT", 5000)))