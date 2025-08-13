import cv2

def blur_video(input_path, output_path, blur_strength=15):
    # Open the video file
    cap = cv2.VideoCapture(input_path)
    
    # Get the width, height, and frames per second of the video
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    # Define the codec and create VideoWriter object
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    sucess, frame = cap.read()

    face = cv2.CascadeClassifier('faces.xml') 
    while sucess:
        faces = face.detectMultiScale(frame, scaleFactor=1.3, minNeighbors=5, minSize=(30, 30))
        for (x, y, w, h) in faces:
            
            # place blur  around the detected face
            frame[x:x+w, y:y+h] = cv2.blur(frame[x:x+w, y:y+h], (blur_strength, blur_strength))
        
        # Write the blurred frame to the output video
        out.write(frame)
        sucess, frame = cap.read()

    # Release everything if job is done
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print("Video processing complete. Output saved to:", output_path)

# Example usage
blur_video('input video.mp4', 'output_blurred_video.avi', 50)