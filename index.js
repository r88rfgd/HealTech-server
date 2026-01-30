const express = require('express');
const cors = require('cors');
const multer = require('multer');
const { GoogleGenerativeAI, HarmCategory, HarmBlockThreshold } = require("@google/generative-ai");

// --- LOCAL AI DEPENDENCIES ---
const tf = require('@tensorflow/tfjs'); // Changed from tfjs-node
const cocoSsd = require('@tensorflow-models/coco-ssd');
const { createCanvas, loadImage } = require('canvas');

// --- CONFIGURATION ---
const GOOGLE_API_KEY = "AIzaSyBtC805wreTIMwc4Vq-RsLXpAJa9hAm6Xw"; 
const app = express();
const upload = multer({ storage: multer.memoryStorage() });

app.use(cors());
app.use(express.json({ limit: '50mb' }));

// --- INITIALIZE MODELS ---
const genAI = new GoogleGenerativeAI(GOOGLE_API_KEY);
const geminiModel = genAI.getGenerativeModel({
    model: "gemini-2.5-flash", 
    safetySettings: [
        { category: HarmCategory.HARM_CATEGORY_HARASSMENT, threshold: HarmBlockThreshold.BLOCK_NONE },
        { category: HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT, threshold: HarmBlockThreshold.BLOCK_NONE },
    ]
});

// Load local detection model (COCO-SSD)
let objectDetectionModel;
(async () => {
    console.log("Loading local AI model for human detection...");
    objectDetectionModel = await cocoSsd.load();
    console.log("✅ Local Human Detection Model Loaded!");
})();

// --- ROUTE 1: Detect Person (LOCAL - NO API LIMITS) ---
app.post('/detect', async (req, res) => {
    try {
        const { image } = req.body;
        if (!image) return res.json({ human_detected: false });

        // 1. Convert Base64 to a Canvas Image that TensorFlow can read
        const base64Data = image.replace(/^data:image\/\w+;base64,/, "");
        const imgBuffer = Buffer.from(base64Data, 'base64');
        const img = await loadImage(imgBuffer);
        
        const canvas = createCanvas(img.width, img.height);
        const ctx = canvas.getContext('2d');
        ctx.drawImage(img, 0, 0);

        // 2. Run Local Detection
        // This runs on your CPU/GPU, not Google's servers.
        const predictions = await objectDetectionModel.detect(canvas);

        // 3. Check if any prediction is a "person"
        const personFound = predictions.some(prediction => prediction.class === 'person');
        
        console.log("Local Detection Results:", personFound ? "Person Detected" : "No Person");
        res.json({ human_detected: personFound });

    } catch (e) {
        console.error("Local Detect Error:", e);
        // Fallback: If local fails, return false safely
        res.json({ human_detected: false });
    }
});

// --- ROUTE 2: Transcribe (Uses Gemini - Has Rate Limits) ---
app.post('/transcribe', upload.single('file'), async (req, res) => {
    try {
        if (!req.file) return res.json({ transcription: "" });
        
        // Simple retry helper for the external API calls
        const retry = async (retries = 3) => {
            for (let i = 0; i < retries; i++) {
                try {
                    return await geminiModel.generateContent([
                        "Transcribe this audio exactly.",
                        { inlineData: { data: req.file.buffer.toString('base64'), mimeType: req.file.mimetype || "audio/wav" } }
                    ]);
                } catch (e) {
                    if (i === retries - 1) throw e;
                    await new Promise(r => setTimeout(r, 2000 * (i + 1)));
                }
            }
        };

        const result = await retry();
        res.json({ transcription: result.response.text().trim() });
    } catch (e) {
        console.error("Transcribe Error:", e.message);
        res.json({ transcription: "" });
    }
});

// --- ROUTE 3: Medical Advice (Uses Gemini - Has Rate Limits) ---
app.post('/medical-advice', async (req, res) => {
    try {
        const { age, symptoms, allergies, medical_history, lang } = req.body;
        const prompt = `Patient: Age ${age}, Symptoms ${symptoms}, Allergies ${allergies}. Suggest 2 problems and 2 remedies. Disclaimer: I am an AI.`;
        
        const result = await geminiModel.generateContent(prompt);
        res.json({ result: result.response.text() });
    } catch (e) {
        console.error("Medical Error:", e.message);
        res.json({ result: "Error processing request." });
    }
});

const PORT = process.env.PORT || 3000;
app.listen(PORT, () => console.log(`Server running on port ${PORT}`));