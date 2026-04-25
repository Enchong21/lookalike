const { useState, useEffect, useRef } = React;

const App = () => {
    const videoRef = useRef(null);
    const canvasRef = useRef(null);
    const [stream, setStream] = useState(null);
    const [faceLandmarker, setFaceLandmarker] = useState(null);
    const [handLandmarker, setHandLandmarker] = useState(null);
    const [activeGesture, setActiveGesture] = useState(null);
    const [photoData, setPhotoData] = useState(null);
    const [status, setStatus] = useState("Loading AI Model...");

    // Sound configuration
    const soundUrls = {
        pop: 'https://cdn.pixabay.com/download/audio/2022/03/15/audio_247514a60c.mp3?filename=pop-39222.mp3',
        success: 'https://cdn.pixabay.com/download/audio/2021/08/04/audio_0625c1539c.mp3?filename=success-1-6297.mp3'
    };
    const audioCache = useRef({});

    // Extensible Gestures Configuration using AI Blendshapes (more reliable than pixel colors)
    const gestures = [
        {
            id: 'speed',
            image: 'speed.jpg',
            soundId: 'pop',
            position: { x: 50, y: 15 }, // Top center
            detect: (blendshapes) => {
                if (!blendshapes) return false;
                // Shutting eyes detection - lowered threshold slightly so it triggers more reliably
                const blinkL = blendshapes.find(b => b.categoryName === 'eyeBlinkLeft')?.score || 0;
                const blinkR = blendshapes.find(b => b.categoryName === 'eyeBlinkRight')?.score || 0;
                
                return (blinkL > 0.35 && blinkR > 0.35);
            }
        },
        {
            id: 'tongue',
            image: 'tongue.jpg',
            soundId: 'pop',
            position: { x: 60, y: 50 }, // % from left, % from top
            detect: (blendshapes, hands) => {
                // Two hands up logic:
                let twoHandsUp = false;
                if (hands && hands.length >= 2) {
                    // Check if middle finger tips (index 12) are above wrists (index 0) - meaning hands are pointing up
                    const hand1Up = hands[0][12].y < hands[0][0].y;
                    const hand2Up = hands[1][12].y < hands[1][0].y;
                    if (hand1Up && hand2Up) twoHandsUp = true;
                }

                const jawOpen = blendshapes ? (blendshapes.find(b => b.categoryName === 'jawOpen')?.score || 0) : 0;
                
                // Triggers if jaw is open OR two hands are up
                return (jawOpen > 0.15 || twoHandsUp);
            }
        },
        {
            id: 'smile',
            image: 'smile.jpg',
            soundId: 'success',
            position: { x: 10, y: 50 },
            detect: (blendshapes) => {
                if (!blendshapes) return false;
                // Smile detection
                const smileL = blendshapes.find(b => b.categoryName === 'mouthSmileLeft')?.score || 0;
                const smileR = blendshapes.find(b => b.categoryName === 'mouthSmileRight')?.score || 0;
                
                // Lowered slightly to trigger more easily
                return (smileL > 0.4 && smileR > 0.4);
            }
        },
        {
            id: 'think',
            image: 'think.jpg',
            soundId: 'pop',
            position: { x: 20, y: 20 },
            detect: (blendshapes, hands, faceLandmarks) => {
                if (!hands || hands.length === 0 || !faceLandmarks) return false;
                for (let hand of hands) {
                    // Check if index finger is up and others are curled
                    const indexUp = hand[8].y < hand[6].y;
                    const middleDown = hand[12].y > hand[10].y;
                    
                    if (indexUp && middleDown) {
                        // Check distance to lip (landmark 13 is upper lip)
                        const distToLip = Math.sqrt(Math.pow(hand[8].x - faceLandmarks[13].x, 2) + Math.pow(hand[8].y - faceLandmarks[13].y, 2));
                        if (distToLip < 0.15) return true;
                    }
                }
                return false;
            }
        },
        {
            id: 'nerd',
            image: 'nerd.jpg',
            soundId: 'success',
            position: { x: 80, y: 20 },
            detect: (blendshapes, hands, faceLandmarks) => {
                if (!hands || hands.length === 0 || !faceLandmarks) return false;
                for (let hand of hands) {
                    const indexUp = hand[8].y < hand[6].y;
                    const middleDown = hand[12].y > hand[10].y;
                    
                    if (indexUp && middleDown) {
                        // Check distance to nose bridge (landmark 168 is between eyes/nose bridge)
                        const distToNose = Math.sqrt(Math.pow(hand[8].x - faceLandmarks[168].x, 2) + Math.pow(hand[8].y - faceLandmarks[168].y, 2));
                        if (distToNose < 0.15) return true;
                    }
                }
                return false;
            }
        }
    ];

    useEffect(() => {
        // Preload sounds
        Object.keys(soundUrls).forEach(key => {
            audioCache.current[key] = new Audio(soundUrls[key]);
        });

        // Initialize MediaPipe natively
        const initMediaPipe = async () => {
            try {
                // Wait for the native module script in index.html to load and attach MediaPipe to window
                let retries = 0;
                while (!window.MediaPipeVision && retries < 50) {
                    await new Promise(r => setTimeout(r, 100));
                    retries++;
                }
                
                if (!window.MediaPipeVision) {
                    throw new Error("MediaPipe native module failed to load.");
                }
                
                const { FaceLandmarker, HandLandmarker, FilesetResolver } = window.MediaPipeVision;
                
                const filesetResolver = await FilesetResolver.forVisionTasks(
                    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.3/wasm"
                );
                
                const fLandmarker = await FaceLandmarker.createFromOptions(filesetResolver, {
                    baseOptions: {
                        modelAssetPath: `https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task`,
                        delegate: "GPU"
                    },
                    outputFaceBlendshapes: true,
                    runningMode: "VIDEO",
                    numFaces: 1
                });
                
                const hLandmarker = await HandLandmarker.createFromOptions(filesetResolver, {
                    baseOptions: {
                        modelAssetPath: `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`,
                        delegate: "GPU"
                    },
                    runningMode: "VIDEO",
                    numHands: 2
                });
                
                setFaceLandmarker(fLandmarker);
                setHandLandmarker(hLandmarker);
                setStatus("AI Model Ready. Looking for faces...");
            } catch (err) {
                console.error("Failed to load MediaPipe", err);
                setStatus("Error loading AI model");
            }
        };

        initMediaPipe();

        // Initialize webcam
        navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } }).then((s) => {
            setStream(s);
            if (videoRef.current) {
                videoRef.current.srcObject = s;
            }
        }).catch(err => {
            console.error("Error accessing webcam", err);
            setStatus("Please allow webcam access");
        });

        return () => {
            if (stream) stream.getTracks().forEach(track => track.stop());
        };
    }, []);

    const playSound = (soundId) => {
        const a = audioCache.current[soundId];
        if (a) {
            a.currentTime = 0;
            // Catch error if user hasn't interacted with document yet
            a.play().catch(e => console.log('Audio play blocked until user interaction'));
        }
    };

    const analyzeFrame = (faceResults, handResults) => {
        const blendshapes = faceResults?.faceBlendshapes?.[0]?.categories;
        const faceLandmarks = faceResults?.faceLandmarks?.[0];
        const hands = handResults?.landmarks;
        
        // Find the first matching gesture
        for (let g of gestures) {
            if (g.detect(blendshapes, hands, faceLandmarks)) {
                return g;
            }
        }
        return null;
    };

    const lastVideoTime = useRef(-1);
    const renderLoop = () => {
        if (faceLandmarker && handLandmarker && videoRef.current && videoRef.current.readyState >= 2 && !photoData) {
            const startTimeMs = performance.now();
            if (lastVideoTime.current !== videoRef.current.currentTime) {
                lastVideoTime.current = videoRef.current.currentTime;
                const faceResults = faceLandmarker.detectForVideo(videoRef.current, startTimeMs);
                const handResults = handLandmarker.detectForVideo(videoRef.current, startTimeMs);
                
                if ((faceResults.faceLandmarks && faceResults.faceLandmarks.length > 0) || (handResults.landmarks && handResults.landmarks.length > 0)) {
                    setStatus("");
                    const detectedGestureObj = analyzeFrame(faceResults, handResults);
                    
                    setActiveGesture(prev => {
                        // Play sound when gesture starts
                        if (detectedGestureObj && (!prev || prev.id !== detectedGestureObj.id)) {
                            playSound(detectedGestureObj.soundId);
                        }
                        return detectedGestureObj;
                    });
                } else {
                    setStatus("No face detected");
                    setActiveGesture(null);
                }
            }
        }
        if (!photoData) {
            requestAnimationFrame(renderLoop);
        }
    };

    useEffect(() => {
        let frameId;
        if (!photoData && faceLandmarker && handLandmarker) {
            frameId = requestAnimationFrame(renderLoop);
        }
        return () => cancelAnimationFrame(frameId);
    }, [faceLandmarker, handLandmarker, photoData]);

    const takePhoto = () => {
        if (!videoRef.current) return;
        const canvas = canvasRef.current;
        const ctx = canvas.getContext('2d');
        const v = videoRef.current;
        
        canvas.width = v.videoWidth;
        canvas.height = v.videoHeight;
        
        // Mirror drawing since video is mirrored in CSS
        ctx.translate(canvas.width, 0);
        ctx.scale(-1, 1);
        ctx.drawImage(v, 0, 0, canvas.width, canvas.height);
        
        // Reset scale to draw floating image normally on top
        ctx.setTransform(1, 0, 0, 1, 0, 0);

        if (activeGesture) {
            const img = new Image();
            img.src = activeGesture.image;
            img.onload = () => {
                const imgW = 200;
                const imgH = 200;
                // Calculate position based on percentages
                const xPos = (activeGesture.position.x / 100) * canvas.width - (imgW / 2);
                const yPos = (activeGesture.position.y / 100) * canvas.height - (imgH / 2);
                
                ctx.drawImage(img, xPos, yPos, imgW, imgH);
                setPhotoData(canvas.toDataURL('image/png'));
            };
        } else {
            setPhotoData(canvas.toDataURL('image/png'));
        }
    };

    const downloadPhoto = () => {
        const a = document.createElement('a');
        a.href = photoData;
        a.download = 'look-a-like.png';
        a.click();
    };

    const retakePhoto = () => {
        setPhotoData(null);
    };

    return (
        <div className="container">
            <h1>Look-a-like Simulator</h1>
            
            <div className="video-container" style={{ display: photoData ? 'none' : 'block' }}>
                {status && <div className="status-text">{status}</div>}
                <video ref={videoRef} autoPlay playsInline muted />
                
                {activeGesture && (
                    <img 
                        src={activeGesture.image} 
                        className="floating-element" 
                        style={{ 
                            top: `${activeGesture.position.y}%`, 
                            left: `${activeGesture.position.x}%`,
                            transform: 'translate(-50%, -50%)'
                        }} 
                        alt={activeGesture.id}
                    />
                )}
            </div>

            <div className="video-container photo-preview-container" style={{ display: photoData ? 'block' : 'none' }}>
                <canvas ref={canvasRef} />
            </div>

            <div className="controls">
                {!photoData ? (
                    <button onClick={takePhoto}>📸 Take Photo</button>
                ) : (
                    <>
                        <button onClick={retakePhoto}>🔄 Retake</button>
                        <button onClick={downloadPhoto}>💾 Download</button>
                    </>
                )}
            </div>
        </div>
    );
};

const root = ReactDOM.createRoot(document.getElementById('root'));
root.render(<App />);
