import express from 'express';
import cors from 'cors';
import multer from 'multer';
import sqlite3 from 'sqlite3';
import { open } from 'sqlite';
import path from 'path';
import { fileURLToPath } from 'url';
import fs from 'fs';
import { v4 as uuidv4 } from 'uuid';
import WebSocket from 'ws';
import ffmpeg from 'fluent-ffmpeg';
import { PassThrough } from 'stream';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
app.use(cors());
app.use(express.json());
app.use('/uploads', express.static(path.join(__dirname, 'uploads')));
app.use(express.static(__dirname));

// Ensure uploads directory exists
const uploadsDir = path.join(__dirname, 'uploads');
if (!fs.existsSync(uploadsDir)) {
    fs.mkdirSync(uploadsDir);
}

const storage = multer.diskStorage({
    destination: function (req, file, cb) {
        cb(null, 'uploads/');
    },
    filename: function (req, file, cb) {
        const ext = file.mimetype.split('/')[1] || 'webm';
        cb(null, Date.now() + '-' + Math.round(Math.random() * 1E9) + '.' + ext);
    }
});
const upload = multer({ storage: storage });

let db;

async function initializeDb() {
    db = await open({
        filename: path.join(__dirname, 'database.sqlite'),
        driver: sqlite3.Database
    });

    await db.exec(`
        CREATE TABLE IF NOT EXISTS comments (
            id TEXT PRIMARY KEY,
            userName TEXT,
            userAvatar TEXT,
            text TEXT,
            audioUrl TEXT,
            audioDuration INTEGER,
            time INTEGER,
            location TEXT,
            likes INTEGER,
            liked BOOLEAN,
            isAuthorLiked BOOLEAN,
            parentId TEXT
        )
    `);
}

// 阿里云声音事件检测接口
app.post('/api/detect-singing', upload.single('audio'), async (req, res) => {
    try {
        if (!req.file) {
            return res.status(400).json({ error: 'No audio file provided' });
        }

        const ALIYUN_APPKEY = process.env.ALIYUN_APPKEY || '7Tx1uOY1B7ctbDxy';
        const ALIYUN_TOKEN = process.env.ALIYUN_TOKEN || '5ecc18e0d54143108247873e7e988228';
        
        const audioPath = req.file.path;
        console.log("收到音频文件，开始后端 FFmpeg 转码:", audioPath);

        // 使用 FFmpeg 将 WebM 转码为 16000Hz, 16bit, 单声道 PCM 内存 Buffer
        const pcmBuffer = await new Promise((resolve, reject) => {
            const outChunks = [];
            const outStream = new PassThrough();
            outStream.on('data', chunk => outChunks.push(chunk));
            outStream.on('end', () => resolve(Buffer.concat(outChunks)));
            outStream.on('error', reject);

            ffmpeg(audioPath)
                .outputFormat('s16le') // 16bit little-endian pcm
                .audioChannels(1)      // 单声道
                .audioFrequency(16000) // 16000Hz
                .on('error', (err) => {
                    console.error('FFmpeg 转码错误:', err);
                    reject(err);
                })
                .pipe(outStream, { end: true });
        });

        console.log("后端转码成功，PCM 大小:", pcmBuffer.length);

        // 通过 WebSocket 连接阿里云
        const url = `wss://nls-gateway-cn-shanghai.aliyuncs.com/ws/v1?token=${ALIYUN_TOKEN}`;
        const ws = new WebSocket(url);
        
        let isSingingDetected = false;
        let finalConfidence = 0;
        const taskId = uuidv4().replace(/-/g, '');

        const result = await new Promise((resolve, reject) => {
            let timeoutId = setTimeout(() => {
                ws.close();
                resolve({ isSinging: false, confidence: 0, error: 'Timeout' });
            }, 15000);

            ws.on('open', () => {
                console.log("后端阿里云 WebSocket 已连接");
                const startCmd = {
                    header: {
                        appkey: ALIYUN_APPKEY,
                        message_id: uuidv4().replace(/-/g, ''),
                        name: "StartDetection",
                        namespace: "AudioEventDetection",
                        task_id: taskId
                    },
                    payload: { format: "PCM", sample_rate: 16000 }
                };
                ws.send(JSON.stringify(startCmd));

                // 分块发送 PCM 数据
                const chunkSize = 3200;
                let offset = 0;
                
                const sendInterval = setInterval(() => {
                    if (ws.readyState !== WebSocket.OPEN) {
                        clearInterval(sendInterval);
                        return;
                    }
                    
                    if (offset < pcmBuffer.length) {
                        const end = Math.min(offset + chunkSize, pcmBuffer.length);
                        ws.send(pcmBuffer.slice(offset, end));
                        offset = end;
                    } else {
                        clearInterval(sendInterval);
                        const stopCmd = {
                            header: {
                                appkey: ALIYUN_APPKEY,
                                message_id: uuidv4().replace(/-/g, ''),
                                name: "StopDetection",
                                namespace: "AudioEventDetection",
                                task_id: taskId
                            }
                        };
                        ws.send(JSON.stringify(stopCmd));
                    }
                }, 40);
            });

            ws.on('message', (data) => {
                const response = JSON.parse(data.toString());
                const name = response.header.name;

                if (name === 'TaskResult' && response.payload && response.payload.result) {
                    const events = response.payload.result;
                    events.forEach(ev => {
                        if (ev.event_type === 'Singing') {
                            if (ev.confidence > finalConfidence) {
                                finalConfidence = ev.confidence;
                                isSingingDetected = ev.confidence >= 0.7;
                            }
                        }
                    });
                }

                if (name === 'DetectionCompleted' || name === 'TaskFailed') {
                    if (name === 'TaskFailed') console.error("后端阿里云检测失败:", response);
                    clearTimeout(timeoutId);
                    ws.close();
                    resolve({ isSinging: isSingingDetected, confidence: finalConfidence });
                }
            });

            ws.on('error', (error) => {
                console.error("后端 WebSocket 报错:", error);
                clearTimeout(timeoutId);
                resolve({ isSinging: false, confidence: 0 });
            });
        });

        // 这里为了配合你前端既有的逻辑，我们只返回检测结果，
        // 实际语音还是保存在前端的 supabase 里，这个上传的文件只是临时用来检测的
        // 可以在这里加上 fs.unlinkSync(audioPath) 删掉临时文件
        res.status(200).json(result);

    } catch (error) {
        console.error('后端处理错误:', error);
        res.status(500).json({ error: error.message, isSinging: false, confidence: 0 });
    }
});

// Vercel serverless export
export default app;

const PORT = process.env.PORT || 3001;
initializeDb().then(() => {
    app.listen(PORT, () => {
        console.log(`Backend server running on port ${PORT}`);
    });
});
