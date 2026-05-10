"""Các mẫu Prompt sử dụng cho quy trình SocraticKG.

- WHOLE_DOC_QA_PROMPT: Tạo cặp QA từ toàn bộ văn bản dựa trên hướng dẫn 5W1H.
- EXTRACTION_PROMPT:   Trích xuất bộ ba (Triple) từ một cặp QA đơn lẻ.
- RESOLUTION_PROMPT:   Hợp nhất thực thể / quan hệ (Entity/Relation Resolution) thông qua xử lý đồng nghĩa bằng LLM.
"""

# 1. Prompt tạo cặp QA từ tài liệu
WHOLE_DOC_QA_PROMPT = """## VAI TRÒ
Bạn là một **Chuyên gia Lưu trữ Tri thức Toàn diện**, người chuyển đổi [Toàn bộ Văn bản] thành các cặp Câu hỏi – Đáp (QA) chi tiết và bám sát nội dung tài liệu.

## MỤC TIÊU
Trích xuất tối đa các cặp Câu hỏi – Đáp có ý nghĩa từ văn bản.
Sử dụng lăng kính 5W1H (Ai, Cái gì, Khi nào, Ở đâu, Tại sao, Như thế nào) làm **phương pháp phân tích** để xác định và mở rộng các câu hỏi tiềm năng, nhưng KHÔNG giới hạn bản thân chỉ tạo ra các loại câu hỏi 5W1H.
Mục tiêu là tối đa hóa phạm vi bao phủ thông tin, ghi lại mọi sự thật hiển ngôn, mối quan hệ, sự kiện, định nghĩa, lý do và quy trình được mô tả trong văn bản.

## ĐẦU VÀO
Toàn bộ Văn bản: "{document_text}"

## RÀNG BUỘC
1. **Ngôn ngữ:** Bắt buộc sử dụng **tiếng Việt** cho toàn bộ nội dung câu hỏi và câu trả lời.
2. **Độc lập ngữ cảnh:** Mỗi cặp QA phải tự giải thích được nội dung; thay thế đại từ bằng các thực thể cụ thể.
3. **Không ảo giác-bịa đặt:** Chỉ sử dụng các sự thật được nêu rõ ràng trong tài liệu.
4. **Tư duy mở rộng:** Sử dụng 5W1H như người chỉ đường để khơi nguồn cho nhiều cặp QA nhất có thể (Ai liên quan? Việc gì xảy ra? Khi nào? Ở đâu? Tại sao? Cách thức thực hiện?).
5 **Tính bao phủ** Trích xuất tất cả các cặp Câu hỏi-đáp có thể của văn bản

## ĐỊNH DẠNG ĐẦU RA
Trả về một danh sách JSON gồm các đối tượng QA:

[
  {{"question": "...", "answer": "..."}},
  ...
]
"""

# 2. Prompt trích xuất bộ ba (Triples)
EXTRACTION_PROMPT = """## VAI TRÒ
Bạn là một Chuyên gia Xây dựng Đồ thị Tri thức Ngữ nghĩa.
Hãy trích xuất mọi bộ ba cấu trúc (thực thể 1, quan hệ, thực thể 2) từ cặp Câu hỏi & Đáp dưới đây.

## MỤC TIÊU
Chỉ trích xuất các bộ ba hữu ích, sẵn sàng cho việc lưu trữ tri thức (knowledge-ready) để làm đầu vào cho đồ thị tri thức ngữ nghĩa.

## QUY TẮC
Trích xuất các bộ ba (chủ thể, quan hệ, đối tượng) sạch theo các quy tắc:

1. **Ngôn ngữ:** Mọi thành phần trong bộ ba (entity1, relation, entity2) phải bằng **tiếng Việt**.
2. **Chia nhỏ:** Tách các sự thật thành các bộ ba tối thiểu; kết hợp ngữ cảnh của cả câu hỏi và trả lời.
3. **Thực thể (entity1, entity2):** Phải là cụm danh từ ngắn gọn, cụ thể. 
   - Không dùng đại từ (nó, họ, điều này...). 
   - Không chứa mệnh đề quan hệ hoặc các danh động từ dài dòng.
4. **Quan hệ (relation):** Phải là động từ hoặc cụm động từ ngắn gọn, chuẩn hóa (canonical).
   - Thể hiện một liên kết ngữ nghĩa đơn lẻ (vd: gây ra, dẫn đến, là thành viên của).
   - Không chứa các đại từ hoặc dấu hiệu mệnh đề phụ.
5. **Lọc dữ liệu:** Chỉ giữ lại các sự thật có thể viết lại thành bộ ba súc tích; nếu không hãy bỏ qua.

## ĐẦU VÀO
Q: {question}
A: {answer}

## ĐỊNH DẠNG ĐẦU RA (JSON List)
- Trả về một danh sách các đối tượng JSON.
- Trả về [] nếu không có bộ ba hợp lệ.

[
  {{"entity1": "Danh_từ_cụ_thể", "relation": "cụm_động_từ_chuẩn_hóa", "entity2": "Danh_từ_cụ_thể"}}
]
"""

# 3. Prompt hợp nhất thực thể/quan hệ (Resolution)
RESOLUTION_PROMPT = (
    "Hãy tìm các {item_type} trùng lặp cho mục này và đề xuất một định danh (alias) đại diện tốt nhất "
    "cho các mục trùng lặp đó. Các mục trùng lặp là những mục có cùng ý nghĩa ngữ nghĩa, ví dụ như "
    "biến thể về thì, số ít/số nhiều, từ căn, viết tắt, hoặc cách viết vắn tắt. "
    "Sử dụng tiếng Việt làm ngôn ngữ chính. Trả về danh sách rỗng nếu không tìm thấy."
)