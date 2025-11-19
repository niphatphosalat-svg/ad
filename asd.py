import cv2
import datetime
import os
import urllib.request
import platform
import threading
import time
import pyttsx3

# โหลด Haar cascade สำหรับรถยนต์ (ดาวน์โหลดอัตโนมัติถ้าไม่มี)
cascade_url = 'https://raw.githubusercontent.com/andrewssobral/vehicle_detection_haarcascades/master/cars.xml'
cascade_path = 'haarcascade_car.xml'
if not os.path.exists(cascade_path):
    print('Downloading Haar cascade for car detection...')
    urllib.request.urlretrieve(cascade_url, cascade_path)

car_cascade = cv2.CascadeClassifier(cascade_path)

# เปิดกล้อง
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print('ไม่พบกล้อง')
    exit()

# ฟังก์ชันพูด (text-to-speech)
def speak(text):
    try:
        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()
    except Exception as e:
        print('Speech error:', e)

last_car_time = None
car_detected = False

while True:
    ret, frame = cap.read()
    if not ret:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    cars = car_cascade.detectMultiScale(gray, 1.1, 3, minSize=(60,60))
    car_count = 0
    for (x, y, w, h) in cars:
        car_count += 1
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, f'car', (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
    # แสดงจำนวนรถยนต์และ timestamp
    timestamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    cv2.putText(frame, f'Time: {timestamp}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)
    cv2.putText(frame, f'Cars: {car_count}', (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

    # ตรวจจับเหตุการณ์รถผ่าน (จากไม่มี -> มีรถ)
    if car_count > 0 and not car_detected:
        last_car_time = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        print(f'Car passed at {last_car_time}')
        threading.Thread(target=speak, args=(f'Car passed at {last_car_time}',), daemon=True).start()
        car_detected = True
    elif car_count == 0:
        car_detected = False
    if last_car_time:
        cv2.putText(frame, f'Last car: {last_car_time}', (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,128,255), 2)

    cv2.imshow('Car Detection', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
