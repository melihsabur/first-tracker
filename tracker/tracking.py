import cv2 as cv
import time
import psutil




cap = cv.VideoCapture('melihsabur.mp4')

fourcc = cv.VideoWriter_fourcc(*'XVID')
fps = 20.0
frame_width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))

out = cv.VideoWriter('melihsabur2.avi', fourcc, fps, (frame_width, frame_height))


if not cap.isOpened():
    print("video açılamadı")
    exit()
ret, frame = cap.read()
cv.namedWindow("video")
bbox = cv.selectROI("video", frame)


tracker_list = [
    cv.legacy.TrackerKCF_create,
    cv.legacy.TrackerCSRT_create,
    cv.legacy.TrackerMOSSE_create
    ]
tracker_names = ['KCF', 'CSRT', 'MOSSE']
colors = [
    (0, 255, 0), #kcf
    (255, 0, 0), #csrt
    (0, 0, 255)  #mosse
]

trackers = []
for tracker_fn in tracker_list:
    t = tracker_fn()
    t.init(frame, bbox)
    trackers.append(t)


physical_cores = psutil.cpu_count(logical=False)
logical_cores = psutil.cpu_count(logical=True)


while True:
    ret, frame = cap.read()
    if not ret:
        print("olmadı")
        break

    for i, tracker in enumerate(trackers):
        start_time = time.time()    
        success, box = tracker.update(frame)
        end_time = time.time()

        elapsed_time = end_time - start_time
        fps = 1 / elapsed_time if elapsed_time > 0 else 0

        color = colors[i]
        name = tracker_names[i]

        if success:
            x, y, w, h = [int(v) for v in box]
            cv.rectangle(frame, (x, y), (x + w, y+h), color, 2)
            cv.putText(frame, f"tracker {name}", (x, y - 10), cv.FONT_HERSHEY_COMPLEX, 0.7, color, 2)
        else:
            cv.putText(frame, f"tracker failed {name}", (30, 30 + 30*i), cv.FONT_HERSHEY_COMPLEX, 0.75, color, 2)

        cv.putText(frame, f"{name} FPS: {fps:.2f}", (1120, 30 + 30*i), cv.FONT_HERSHEY_COMPLEX, 0.5, color, 2)

   
    usage_per_core = psutil.cpu_percent(interval=0, percpu=True)
    total_cpu_usage = psutil.cpu_percent(interval=0)


    cv.putText(frame, f"Physical cores: {physical_cores}", (10, 750), cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv.putText(frame, f"Logical cores: {logical_cores}", (10, 775), cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv.putText(frame, f"Total CPU usage: {total_cpu_usage:.1f}%", (10, 800), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)


    for i, usage in enumerate(usage_per_core):
        y_pos = frame_height - 90 + i * 20
        text = f"Core {i}: {usage:.1f}%"
        cv.putText(frame, text, (1120, 720 + 30*i), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    out.write(frame)


    cv.imshow("video", frame)
    if cv.waitKey(30) & 0xFF == ord('q'):
        print("çıkılıyor")
        break
cap.release()
cv.destroyAllWindows()
