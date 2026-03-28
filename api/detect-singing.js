import { v4 as uuidv4 } from 'uuid';
import WebSocket from 'ws';
import ffmpeg from 'fluent-ffmpeg';
import { Readable, PassThrough } from 'stream';

export const config = {
    api: {
        bodyParser: false, // 需要接收原始音频数据
    },
};

export default async function handler(req, res) {
    if (req.method !== 'POST') {
        return res.status(405).json({ error: 'Method not allowed' });
    }

    const ALIYUN_APPKEY = process.env.ALIYUN_APPKEY || '7Tx1uOY1B7ctbDxy';
    const ALIYUN_TOKEN = process.env.ALIYUN_TOKEN || '5ecc18e0d54143108247873e7e988228';

    try {
        // 1. 读取请求中的原始音频二进制数据
        const chunks = [];
        for await (const chunk of req) {
            chunks.push(chunk);
        }
        const audioBuffer = Buffer.concat(chunks);
        
        // 2. 使用 FFmpeg 将 WebM 转码为 16000Hz, 16bit, 单声道 PCM
        const pcmBuffer = await new Promise((resolve, reject) => {
            const inputStream = new PassThrough();
            inputStream.end(audioBuffer);
            
            const outChunks = [];
            const outStream = new PassThrough();
            outStream.on('data', chunk => outChunks.push(chunk));
            outStream.on('end', () => resolve(Buffer.concat(outChunks)));
            outStream.on('error', reject);

            ffmpeg(inputStream)
                .inputFormat('webm')
                .outputFormat('s16le') // 16bit little-endian pcm
                .audioChannels(1)      // 单声道
                .audioFrequency(16000) // 16000Hz
                .on('error', (err) => {
                    console.error('FFmpeg 转码错误:', err);
                    reject(err);
                })
                .pipe(outStream, { end: true });
        });

        // 3. 通过 WebSocket 连接阿里云
        const url = `wss://nls-gateway-cn-shanghai.aliyuncs.com/ws/v1?token=${ALIYUN_TOKEN}`;
        const ws = new WebSocket(url);
        
        let isSingingDetected = false;
        let finalConfidence = 0;
        const taskId = uuidv4().replace(/-/g, '');

        // 包装成 Promise 等待阿里云返回结果
        const result = await new Promise((resolve, reject) => {
            let timeoutId = setTimeout(() => {
                ws.close();
                resolve({ isSinging: false, confidence: 0, error: 'Timeout' });
            }, 15000); // 15秒超时

            ws.on('open', () => {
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
                    clearTimeout(timeoutId);
                    ws.close();
                    resolve({ isSinging: isSingingDetected, confidence: finalConfidence });
                }
            });

            ws.on('error', (error) => {
                clearTimeout(timeoutId);
                reject(error);
            });
        });

        res.status(200).json(result);

    } catch (error) {
        console.error('后端处理错误:', error);
        res.status(500).json({ error: error.message, isSinging: false, confidence: 0 });
    }
}
