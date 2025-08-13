import cv2

def cat_cencor(input_path, output_path):
    # Open the video file
    cap = cv2.VideoCapture(input_path)
    
    # Get the width, height, and frames per second of the video
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    #Get Cat image
    cat_image = cv2.imread('cat.jpg')

    # Define the codec and create VideoWriter object
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    success, frame = cap.read()

    cat_cascade = cv2.CascadeClassifier('faces.xml') 
    while success:
        faces = cat_cascade.detectMultiScale(frame, scaleFactor=1.3, minNeighbors=5, minSize=(30, 30))
        for (x, y, w, h) in faces:
            cat_image = cv2.resize(cat_image, (w+5, h+5))
            # place blur around the detected cat face
            frame[y:y+h+5, x:x+w+5] = cat_image #cv2.blur(frame[y:y+h, x:x+w], (blur_strength, blur_strength))
        
        # Write the blurred frame to the output video
        out.write(frame)
        success, frame = cap.read()

    # Release everything if job is done
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print("Video processing complete. Output saved to:", output_path)

# Example usage
cat_cencor('input video.mp4', 'cat_censored_video.avi')