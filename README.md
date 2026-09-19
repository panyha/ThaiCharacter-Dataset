# Thai Character CNN

อ่าน [Handoff ภาษาไทย](HANDOFF_TH.md) สำหรับคำอธิบายแต่ละส่วนของ Notebook ตัวแปรสำคัญ วิธีอ่านผล ตัวอย่างคำพูดนำเสนอ และลำดับงานสำหรับผู้รับช่วง

เปิด `Project_1_Thai_Character_&_Number_Recognition.ipynb` ด้วย Google Colab หรือ Jupyter แล้วรันตามลำดับ แนะนำ GPU

- กำหนด `DATA_DIR` ให้ชี้โฟลเดอร์ที่มีโฟลเดอร์คลาส เช่น `round2` หรือ `/content/round2`
- `PROFILE='balanced'`: EfficientNetV2-S; `PROFILE='fast'`: MobileNetV3-Large
- หาก GPU memory ไม่พอ ลด `BATCH_SIZE` เป็น 16 หรือ 8
- ค่าเริ่มต้นกัน Test ประมาณ 5% แล้วแบ่งที่เหลือ Train/Validation 80:20 หากมี Test จากอาจารย์แยกอยู่แล้ว ตั้ง `TEST_FRACTION=0`
- ตาราง กราฟ checkpoint และ CSV ทำนาย จะอยู่ใน `outputs/thai_cnn`
- ใช้ `OUT` ต่างกันสำหรับแต่ละการทดลอง เพื่อไม่เขียนทับผลเดิม

## ข้อจำกัดของข้อมูลปัจจุบัน

ตรวจพบ 30,002 JPG ใน 31 คลาส ไม่ใช่ 72 คลาสตามโจทย์ คลาส 163 และ 177 มีภาพเดียว จึงเก็บไว้เฉพาะ Train จำนวนที่ใช้จริงอาจลดลงหลังตรวจภาพเสีย ภาพซ้ำ และ label ขัดแย้ง ผลประเมินยังไม่สามารถแทนข้อมูล 72 คลาสได้ ต้องขอข้อมูลที่เหลือก่อนส่งงานครบตามโจทย์

Notebook ยังไม่ได้ฝึกจริง จึงยังไม่มีผล Accuracy ยืนยัน ตรวจแล้วว่า JSON อ่านได้ โค้ด Python ทั้ง 9 เซลล์ (ไม่นับเซลล์ติดตั้ง) compile ผ่าน และฟังก์ชัน split ผ่านการทดสอบการแยกชุดกับคลาส 1, 2, 3 และหลายพันภาพ เครื่องที่สร้างไฟล์ยังไม่มี Pillow/ชุดไลบรารีฝึก จึงไม่ได้ตรวจ runtime ของ PyTorch, CUDA หรือการดาวน์โหลด pretrained weights

ไฟล์สำหรับแก้ไข/ตรวจสอบ: `build_notebook.js` สร้าง Notebook ใหม่ด้วย Node.js (เขียนทับ Notebook รวม outputs ภายในไฟล์), `validate_notebook.py` ตรวจ syntax และ split logic โดยใช้ Python standard library เท่านั้น
