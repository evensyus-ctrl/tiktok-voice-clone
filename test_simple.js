const fs = require('fs');
const WebSocket = require('ws');
const { execSync } = require('child_process');

const ALIYUN_APPKEY = '7Tx1uOY1B7ctbDxy'; 
const ALIYUN_TOKEN = '5ecc18e0d54143108247873e7e988228';

function generateUUID() {
    return 'xxxxxxxxxxxx4xxxyxxxxxxxxxxxxxxx'.replace(/[xy]/g, function(c) {
        var r = Math.random() * 16 | 0, v = c == 'x' ? r : (r & 0x3 | 0x8);
        return v.toString(16);
    });
}

const inputFile = '/Users/han/Desktop/TraeProjects/Tiktok笔试题/voice_1774541555505.webm';
const outputFile = 'temp_simple.pcm';

console.log('1. 开始转码');
try {
    execSync(`ffmpeg -y -i ${inputFile} -f s16le -ac 1 -ar 16000 ${outputFile} 2>/dev/null`);
    console.log('✅ 转码成功!');
} catch (e) {
    console.error('转码失败', e.message);
    process.exit(1);
}

const pcmData = fs.readFileSync(outputFile);
console.log(`?onst fs = require('fs');
const WebSocket =h}const WebSocket = require('wlsconst { execSync } = require('child?t
const ALIYUN_TOKEN}`;
const ws = new WebSocket(url);
coconst ALIYUN_TOKEN = '5ecc18e0d54143108247873,