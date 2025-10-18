from django.views.decorators.csrf import csrf_exempt
from django.http import JsonResponse
from django.shortcuts import render
from .hand_detector import decode_base64_image, encode_image_to_dataurl, detect_gesture_and_annotate

@csrf_exempt   # 👈 Add this line
def index(request):
    return render(request, 'index.html')
def process_frame(request):
    if request.method == "POST":
        img_data = request.POST.get("frame")
        frame = decode_base64_image(img_data)
        processed_frame, gesture = detect_gesture_and_annotate(frame)
        return JsonResponse({
            "image": encode_image_to_dataurl(processed_frame),
            "gesture": gesture
})
    return JsonResponse({"error": "Invalid request"}, status=400)
