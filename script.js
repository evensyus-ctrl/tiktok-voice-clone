// 核心状态与配置
const AppState = {
    comments: [],
    replyTo: null, // { id, name }
    page: 1,
    pageSize: 10,
    hasMore: true,
    isLoading: false,
    currentPlayingAudioId: null,
};

// ================= 阿里云声音事件检测 (后端中转版) =================
// 彻底放弃前端转码，将原始录音发给 Vercel Serverless Function 处理

// ================= TensorFlow.js + YAMNet (纯前端高精度声音分类) =================
// YAMNet 是 Google 训练的深度神经网络，可以直接在浏览器内对音频进行 521 种分类（包含 Speech, Singing, Music 等）

let yamnetModel = null;
let yamnetClassMap = null;

// 初始化 YAMNet 模型 (只在第一次调用时加载)
async function loadYAMNet() {
    if (yamnetModel) return yamnetModel;
    console.log("⏳ 正在下载并在浏览器中初始化 YAMNet AI 模型 (约 15MB)...");
    
    // 从 TFHub 加载官方的 YAMNet TFJS 模型
    yamnetModel = await tf.loadGraphModel('https://tfhub.dev/google/tfjs-model/yamnet/tfjs/1', { fromTFHub: true });
    
    // 加载 YAMNet 的分类标签映射表 (521种声音)
    const response = await fetch('https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv');
    const csvText = await response.text();
    
    yamnetClassMap = {};
    const lines = csvText.split('\n');
    for (let i = 1; i < lines.length; i++) { // 跳过表头
        const line = lines[i].trim();
        if (!line) continue;
        // CSV 格式: index,mid,display_name
        const parts = line.split(',');
        const index = parseInt(parts[0]);
        // 名字可能包含逗号，所以取最后的组合
        const name = parts.slice(2).join(',').replace(/"/g, '');
        yamnetClassMap[index] = name;
    }
    
    console.log("✅ YAMNet 模型加载完成！");
    return yamnetModel;
}

// 提前预加载模型，防止第一次点击发语音时卡顿
loadYAMNet().catch(e => console.error("预加载 YAMNet 失败:", e));

async function detectIsSinging(audioBlob) {
    return new Promise(async (resolve) => {
        try {
            console.log("🎤 启动 YAMNet 神经网络声音分析...");
            
            const model = await loadYAMNet();
            if (!model || !yamnetClassMap) {
                console.log("模型未加载成功，降级为普通语音");
                resolve({ isSinging: false, confidence: 0 });
                return;
            }

            // 1. 将 Blob 转换为 16000Hz 的 Float32Array (YAMNet 硬性要求)
            const arrayBuffer = await audioBlob.arrayBuffer();
            const AudioContextClass = window.AudioContext || window.webkitAudioContext;
            const audioContext = new AudioContextClass();
            const audioBuffer = await audioContext.decodeAudioData(arrayBuffer);
            
            const offlineContext = new OfflineAudioContext(1, audioBuffer.duration * 16000, 16000);
            const source = offlineContext.createBufferSource();
            source.buffer = audioBuffer;
            source.connect(offlineContext.destination);
            source.start();
            const renderedBuffer = await offlineContext.startRendering();
            const float32Data = renderedBuffer.getChannelData(0); // [-1.0, 1.0]

            // 2. 将数据转换为 Tensor
            // YAMNet 期望的输入是 shape [None] 的 1D tensor
            const inputTensor = tf.tensor1d(float32Data);

            // 3. 执行推理 (Inference)
            // YAMNet 返回 3 个 tensor: scores, embeddings, spectrogram
            const [scoresTensor, embeddings, spectrogram] = model.predict(inputTensor);

            // scoresTensor 的 shape 是 [N, 521]，N 是时间帧数 (每帧约 0.48 秒)
            // 我们将所有帧的概率取平均值，得到整个音频的综合概率
            const meanScores = scoresTensor.mean(0); 
            const scoresArray = await meanScores.data();
            
            // 清理内存
            tf.dispose([inputTensor, scoresTensor, embeddings, spectrogram, meanScores]);

            // 4. 解析结果
            let maxSingingScore = 0;
            let maxSpeechScore = 0;
            let topClasses = [];
            
            // 遍历 521 个分类，找到我们关心的分类
            for (let i = 0; i < scoresArray.length; i++) {
                const score = scoresArray[i];
                const className = yamnetClassMap[i];
                
                if (className) {
                    topClasses.push({ className, score });
                    
                    const nameLower = className.toLowerCase();
                    // YAMNet 明确有 "Singing", "Music" 等标签
                    if (nameLower.includes("singing") || nameLower.includes("choir")) {
                        if (score > maxSingingScore) maxSingingScore = score;
                    }
                    // YAMNet 明确有 "Speech", "Conversation" 等标签
                    if (nameLower.includes("speech") || nameLower.includes("conversation")) {
                        if (score > maxSpeechScore) maxSpeechScore = score;
                    }
                }
            }
            
            // 打印出最可能的前 3 个声音分类，让你清楚模型听到了什么
            topClasses.sort((a, b) => b.score - a.score);
            console.log("🏆 [Audio Analysis] 模型认为最可能的声音前 3 名:");
            for (let i = 0; i < 3; i++) {
                console.log(`    - ${topClasses[i].className}: ${(topClasses[i].score * 100).toFixed(1)}%`);
            }
            
            console.log(`📊 [Audio Analysis] 核心关注指标 -> 唱歌最高概率: ${(maxSingingScore*100).toFixed(1)}%, 说话最高概率: ${(maxSpeechScore*100).toFixed(1)}%`);

            // 5. 判定逻辑
            // 用户要求：只要返回的唱歌最高概率高于 0.5% (0.005)，就判定为唱歌
            if (maxSingingScore > 0.005) { 
                console.log(`🎵 [Decision] 最终判定: 是在唱歌！(触发流光特效)`);
                resolve({ isSinging: true, confidence: parseFloat(maxSingingScore.toFixed(2)) });
            } else {
                console.log(`🗣️ [Decision] 最终判定: 是普通说话。`);
                resolve({ isSinging: false, confidence: 0 });
            }
            console.log("--------------------------------------------------");

        } catch (e) {
            console.error("❌ [Audio Analysis] YAMNet 分析崩溃:", e);
            resolve({ isSinging: false, confidence: 0 });
        }
    });
}
// 请在这里填入你自己在 Supabase 项目后台获取的 URL 和 anon key
const SUPABASE_URL = 'https://ndghbkngkxowukdmlkxf.supabase.co';
const SUPABASE_KEY = 'sb_publishable_p0FfaeGb55RkIxBJZiehRw_m0gMKbIH';
// 注意：前端直接引入 Supabase JS SDK（通过 CDN 或者 ES Module）
// 因为我们在 index.html 中引入了 supabase sdk，它已经在 window 对象上挂载了 supabase
// 为了避免变量名冲突，我们重命名本地实例变量
let supabaseClient;
if (window.supabase) {
    supabaseClient = window.supabase.createClient(SUPABASE_URL, SUPABASE_KEY);
}

// 模拟假数据用于未配置数据库时的 fallback
function generateMockComments() {
    const staticComments = [
        {
            id: 'c_1',
            user: { name: '睡梦', avatar: 'https://api.dicebear.com/7.x/adventurer/svg?seed=Sleep' },
            text: '唱完才发现背景杂音太大了 😔',
            audio: { url: 'https://www.w3schools.com/html/horse.ogg', duration: 3 },
            time: Date.now() - 5 * 24 * 3600 * 1000,
            location: '广东',
            likes: 3,
            liked: false,
            isAuthorLiked: true,
            replyCount: 2,
            replies: [
                {
                    id: 'r_1_1',
                    user: { name: '小八的弹唱日记', avatar: 'https://api.dicebear.com/7.x/adventurer/svg?seed=Author' },
                    text: '其实听不太出来啦，很好听！',
                    time: Date.now() - 4 * 24 * 3600 * 1000,
                    location: '浙江',
                    likes: 1,
                    liked: false
                }
            ]
        },
        {
            id: 'c_2',
            user: { name: '朴实的农民', avatar: 'https://api.dicebear.com/7.x/adventurer/svg?seed=Pig' },
            text: '北京711安可的这首，我哭了',
            audio: null,
            time: Date.now() - 6 * 24 * 3600 * 1000,
            location: '山东',
            likes: 5,
            liked: false,
            isAuthorLiked: true,
            replyCount: 0,
            replies: []
        }
    ];
    return staticComments;
}

// 构建嵌套评论树
function buildCommentTree(flatComments) {
    const commentMap = new Map();
    const roots = [];

    flatComments.forEach(row => {
        const comment = {
            id: row.id,
            user: { name: row.userName, avatar: row.userAvatar },
            text: row.text,
            time: row.time,
            location: row.location,
            likes: row.likes,
            liked: Boolean(row.liked),
            isAuthorLiked: Boolean(row.isAuthorLiked),
            replies: [],
            replyCount: 0
        };
        if (row.audioUrl) {
            // 解析可能存在的额外数据（比如是否唱歌的判断）
            let isSinging = false;
            let confidence = 0;
            let themeKey = 'blue'; // 默认主题
            
            if (row.extraData) {
                try {
                    const extra = JSON.parse(row.extraData);
                    isSinging = !!extra.isSinging;
                    confidence = extra.confidence || 0;
                    
                    // 如果后端有返回绑定的 tagData，则保存到本地状态中
                    if (isSinging && extra.tagData) {
                        if (!AppState.singerTags) AppState.singerTags = {};
                        AppState.singerTags[comment.id] = extra.tagData;
                        themeKey = extra.tagData.theme || 'blue';
                    }
                } catch(e){}
            }
            
            // 针对“其迹”这条本地测试数据，强制设为唱歌类型，方便展示效果
        if (row.id === 'c_3') {
            isSinging = true;
            confidence = 0.98;
            themeKey = 'blue';
            
            // 手动生成或更新 tagData 以确保 c_3 在重新加载时仍有正确的标签
            if (!AppState.singerTags) AppState.singerTags = {};
            if (!AppState.singerTags['c_3']) {
                AppState.singerTags['c_3'] = {
                    singer: "齐秦",
                    percentage: 97,
                    theme: "blue",
                    displayText: `识别为97%的齐秦 · Ta的声音口袋`,
                    shortText: `识别为97%的齐秦`,
                    pureText: `97%的齐秦`
                };
            }
        }
        comment.audio = { url: row.audioUrl, duration: row.audioDuration || 0, isSinging: isSinging, confidence: confidence, theme: themeKey };
        } else {
            comment.audio = null;
        }
        commentMap.set(comment.id, comment);
    });

    flatComments.forEach(row => {
        const comment = commentMap.get(row.id);
        if (!comment) return; // 防御性判断
        
        if (row.parentId) {
            const parent = commentMap.get(row.parentId);
            if (parent) {
                parent.replies.push(comment);
                parent.replyCount = parent.replies.length;
            } else {
                roots.push(comment);
            }
        } else {
            roots.push(comment);
        }
    });

    return roots;
}

// ================= 数据获取与API交互 =================
async function fetchComments() {
    console.log("进入 fetchComments，检查 supabase 对象:", supabaseClient);
    if (!supabaseClient || SUPABASE_URL.includes('YOUR_PROJECT_REF')) {
        console.warn('Supabase 未配置，使用本地逻辑');
        return [];
    }
    
    try {
        console.log("准备发送 Supabase 查询请求...");
        const { data, error } = await supabaseClient
            .from('comments')
            .select('*')
            .order('time', { ascending: false }); // 默认按时间倒序获取
            
        console.log("Supabase 返回的原始数据:", data);
            
        if (error) {
            console.error("Supabase 查询错误:", error);
            throw error;
        }
        
        console.log("开始构建树状结构...");
        const tree = buildCommentTree(data || []);
        console.log("树状结构构建完成:", tree);
        return tree;
    } catch (e) {
        console.error('Fetch comments failed:', e);
        return [];
    }
}
// Removed static data generator

// 工具函数：时间格式化
function formatTime(timestamp) {
    const now = Date.now();
    const diff = now - timestamp;
    if (diff < 60000) return '刚刚';
    if (diff < 3600000) return `${Math.floor(diff/60000)}分钟前`;
    if (diff < 86400000) return `${Math.floor(diff/3600000)}小时前`;
    const d = new Date(timestamp);
    return `${d.getMonth()+1}-${d.getDate()}`;
}

// 工具函数：防XSS
function escapeHTML(str) {
    if (!str) return '';
    return str.replace(/[&<>'"]/g, tag => ({
        '&': '&amp;', '<': '&lt;', '>': '&gt;', "'": '&#39;', '"': '&quot;'
    }[tag]));
}

// 文本展开控制
function truncateText(text, limit = 100) {
    if (!text || text.length <= limit) return escapeHTML(text);
    return `${escapeHTML(text.substring(0, limit))}...<span class="expand-text-btn" data-full="${escapeHTML(text)}">展开</span>`;
}

// ================= DOM 渲染核心 =================
const commentListDOM = document.getElementById('commentList');

function renderCommentItem(comment, isReply = false, parentId = null) {
    if (!comment) return ''; // 防御性判断
    
    const div = document.createElement('div');
    div.className = isReply ? 'reply-item' : 'comment-item';
    div.dataset.id = comment.id;

    // 渲染音频或文本
    let contentHTML = '';
    if (comment.audio && comment.audio.url) {
        // 使用实际加载出来的 duration 作为默认显示
        // 如果数据里没有 duration 或者需要初始化时动态获取，这里先渲染基础结构
        // 我们会通过独立创建 audio 对象预加载元数据
        const initialDuration = Math.ceil(comment.audio.duration || 0);
        
        // 【修改规则】：动态计算组件宽度。基础宽度100px，每秒增加约4px，最大限制160px
        const dynamicWidth = Math.min(160, Math.max(100, 100 + initialDuration * 4));
        
        // 根据时长动态生成波形（长短不一）
        // 每个波形柱子宽度约2px，间距2px，加上一定的安全边距
        // 我们根据动态计算出来的组件总宽度（dynamicWidth）来精确计算能容纳多少根声纹条
        // 减去左侧播放按钮(约30px)和右侧时间(约40px)，剩下的就是声纹容器的宽度
        const availableWaveformWidth = dynamicWidth - 70;
        // 每根柱子占据大概 4px 的空间（包括自身宽度和 margin）
        const barCount = Math.max(4, Math.floor(availableWaveformWidth / 4));
        
        let barsHTML = '';
        for(let i=0; i<barCount; i++) {
            // 随机生成 6px 到 18px 的高度，模拟声音大小
            const height = 6 + Math.random() * 12;
            barsHTML += `<div class="voice-bar" style="height: ${height}px;"></div>`;
        }

        const isSelf = comment.user.name === '我';
        let tagHTML = '';
        if (comment.audio.isSinging) {
            const tagData = getOrGenerateSingerTag(comment.id, isSelf);
            const theme = THEME_CONFIG[tagData.theme] || THEME_CONFIG['blue'];
            
            tagHTML = `
                <div class="singing-tag show" id="tag-${comment.id}">
                    ${tagData.shortText} · ${isSelf ? '我的' : 'Ta的'}声音口袋 <i class="fas fa-chevron-right"></i>
                </div>
            `;
        }

        contentHTML = `
            <div class="voice-message-container">
                <div class="voice-message ${comment.audio.isSinging ? 'is-singing' : ''}" style="width: ${initialDuration ? dynamicWidth + 'px' : 'auto'}" data-audio="${comment.audio.url}" data-id="${comment.id}" data-duration="${initialDuration}">
                    <i class="fas fa-play play-icon"></i>
                    <div class="voice-waveform">
                        ${barsHTML}
                        <div class="voice-progress-line"></div>
                    </div>
                    <span class="voice-duration">${initialDuration ? initialDuration + '"' : '...' }</span>
                </div>
                ${tagHTML}
            </div>`;
            
        // 异步预加载获取真实音频时长
        const tempAudio = new Audio(comment.audio.url);
        tempAudio.addEventListener('loadedmetadata', () => {
            const realDuration = Math.ceil(tempAudio.duration);
            
            // 更新当前评论的数据模型
            comment.audio.duration = realDuration;
            
            // 尝试在 DOM 中找到这个元素并更新
            // 由于 renderList 可能是异步或者后续插入的，这里使用 requestAnimationFrame 或直接查询
            requestAnimationFrame(() => {
                const voiceEl = document.querySelector(`.voice-message[data-id="${comment.id}"]`);
                if (voiceEl && !voiceEl.classList.contains('playing')) {
                    voiceEl.dataset.duration = realDuration;
                    voiceEl.querySelector('.voice-duration').innerText = `${realDuration}"`;
                    
                    // 重新计算宽度和波形数量
                    const newWidth = Math.min(160, Math.max(100, 100 + realDuration * 4));
                    voiceEl.style.width = `${newWidth}px`;
                    
                    // 修复：重新精确计算声纹条数量，填满变长后的组件
                    const availableNewWaveformWidth = newWidth - 70; 
                    const newBarCount = Math.max(4, Math.floor(availableNewWaveformWidth / 4));
                    
                    const waveformContainer = voiceEl.querySelector('.voice-waveform');
                    const existingBars = waveformContainer.querySelectorAll('.voice-bar').length;
                    
                    if (existingBars !== newBarCount) {
                        // 强制重新渲染，确保结构完整
                        let newBarsHTML = '';
                        for(let i=0; i<newBarCount; i++) {
                            const height = 6 + Math.random() * 12;
                            newBarsHTML += `<div class="voice-bar" style="height: ${height}px;"></div>`;
                        }
                        newBarsHTML += `<div class="voice-progress-line"></div>`;
                        waveformContainer.innerHTML = newBarsHTML;
                    }
                }
            });
        });
    } else {
        contentHTML = `<div class="comment-text">${truncateText(comment.text)}</div>`;
    }

    div.innerHTML = `
        <img src="${comment.user.avatar}" class="comment-avatar ${isReply ? 'reply-avatar' : ''}">
        <div class="comment-content">
            <div class="comment-name">${escapeHTML(comment.user.name)}</div>
            ${contentHTML}
            <div class="comment-meta">
                <div class="meta-left">
                    <span>${formatTime(comment.time)}·${escapeHTML(comment.location || '未知')}</span>
                    <span class="reply-btn" data-name="${escapeHTML(comment.user.name)}" data-id="${parentId || comment.id}">回复</span>
                </div>
                <div class="comment-actions-right">
                    <div class="comment-likes ${comment.liked ? 'liked' : ''}" data-id="${comment.id}">
                        <i class="${comment.liked ? 'fas' : 'far'} fa-heart"></i>
                        <span>${comment.likes || ''}</span>
                    </div>
                    <svg class="comment-dislike" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M12 21.35l-1.45-1.32C5.4 15.36 2 12.28 2 8.5 2 5.42 4.42 3 7.5 3c1.74 0 3.41.81 4.5 2.09C13.09 3.81 14.76 3 16.5 3 19.58 3 22 5.42 22 8.5c0 3.78-3.4 6.86-8.55 11.54L12 21.35z"></path>
                        <path d="M12 4 L9 10 L15 15 L12 20" stroke="currentColor" fill="none" stroke-width="2"></path>
                    </svg>
                </div>
            </div>
            ${comment.isAuthorLiked ? '<div class="author-liked">作者赞过</div>' : ''}
        </div>
    `;
    
    // 如果不是回复本身，且有子回复，则把子回复追加到当前 item 的外部（同级结构，或者包裹在一个 wrapper 里）
    if (!isReply && comment.replies && comment.replies.length > 0) {
        const wrapper = document.createElement('div');
        wrapper.className = 'comment-thread-wrapper';
        wrapper.style.width = '100%';
        wrapper.style.display = 'flex';
        wrapper.style.flexDirection = 'column';
        
        wrapper.appendChild(div);
        
        // 最多显示4条回复，超过4条则显示前4条并加上“展开x条回复”
        const displayLimit = 4;
        const displayedReplies = comment.replies.slice(0, displayLimit);
        const remainingCount = comment.replies.length - displayLimit;
        
        const repliesContainer = document.createElement('div');
        repliesContainer.className = 'replies-container';
        
        displayedReplies.forEach((reply) => {
            repliesContainer.appendChild(renderCommentItem(reply, true, comment.id));
        });

        if (remainingCount > 0) {
            const expandBtn = document.createElement('div');
            expandBtn.className = 'expand-replies';
            expandBtn.dataset.parent = comment.id;
            expandBtn.dataset.shown = displayLimit;
            expandBtn.innerHTML = `展开${remainingCount}条回复 <i class="fas fa-chevron-down"></i>`;
            repliesContainer.appendChild(expandBtn);
        }
        
        wrapper.appendChild(repliesContainer);
        
        return wrapper;
    }

    return div;
}

function renderList(append = false) {
    const fragment = document.createDocumentFragment();
    if (AppState.comments && Array.isArray(AppState.comments)) {
        AppState.comments.forEach(c => {
            const el = renderCommentItem(c);
            if (el) fragment.appendChild(el);
        });
    }
    
    if (!append) commentListDOM.innerHTML = '';
    
    // 如果没有评论，显示一个提示
    if (!AppState.comments || AppState.comments.length === 0) {
        commentListDOM.innerHTML = '<div style="text-align: center; color: #888; padding: 40px 0;">暂无评论，快来抢沙发吧~</div>';
    } else {
        commentListDOM.appendChild(fragment);
    }
    
    document.getElementById('totalCommentCount').innerText = `${AppState.comments ? AppState.comments.length : 0} 条评论`;
    document.getElementById('totalCommentCountIcon').innerText = AppState.comments ? AppState.comments.length : 0;
}

// ================= 音频播放系统 =================
const globalAudio = document.getElementById('globalAudioPlayer');
let playbackSpeed = 1;
let isDraggingProgress = false; // 拖拽状态标记

// 确保只绑定一次 timeupdate 和 ended 事件
if (!globalAudio.dataset.eventsBound) {
    globalAudio.addEventListener('timeupdate', () => {
        // 1. 更新评论区波形
        if (AppState.currentPlayingAudioId && !isDraggingProgress) {
            const voiceEl = document.querySelector(`.voice-message[data-id="${AppState.currentPlayingAudioId}"]`);
            if (voiceEl) {
                const duration = globalAudio.duration || parseFloat(voiceEl.dataset.duration) || 1;
                const progress = globalAudio.currentTime / duration;
                updateVoiceProgressUI(voiceEl, progress, globalAudio.currentTime);
            }
        }
        
        // 2. 更新声音口袋页波形
        const pocketPage = document.getElementById('voicePocketPage');
        if (pocketPage && pocketPage.classList.contains('active') && !isPocketDragging) {
            const progressLine = document.getElementById('pocketProgressLine');
            const waveform = document.getElementById('pocketWaveform');
            if (progressLine && waveform) {
                const duration = globalAudio.duration || 1;
                const progress = globalAudio.currentTime / duration;
                progressLine.style.left = `${progress * 100}%`;
                
                const bars = waveform.querySelectorAll('.bar');
                const activeIndex = Math.floor(progress * bars.length);
                bars.forEach((bar, index) => {
                    bar.classList.toggle('played', index <= activeIndex);
                });
            }
        }
    });

    globalAudio.addEventListener('ended', () => {
        // 检查当前是否在声音口袋页内
        const pocketPage = document.getElementById('voicePocketPage');
        if (pocketPage && pocketPage.classList.contains('active')) {
            // 在声音口袋页内，实现无限循环播放
            globalAudio.currentTime = 0;
            globalAudio.play().catch(e => console.error("Pocket Audio loop play failed:", e));
            return; // 阻止后续的停止逻辑
        }

        const prevId = AppState.currentPlayingAudioId;
        stopAllAudio();
        
        // 恢复原总时长显示
        if (prevId) {
            const prevEl = document.querySelector(`.voice-message[data-id="${prevId}"]`);
            if (prevEl) {
                prevEl.querySelector('.voice-duration').innerText = `${prevEl.dataset.duration}"`;
            }
        }
    });
    
    globalAudio.dataset.eventsBound = 'true'; // 标记已绑定
}

// 更新进度 UI 提取为独立函数
function updateVoiceProgressUI(voiceEl, progress, currentTime) {
    // 1. 移动竖向的播放进度线
    const progressLine = voiceEl.querySelector('.voice-progress-line');
    if (progressLine) {
        progressLine.style.left = `${progress * 100}%`;
    }
    
    // 2. 将划过的波形柱子变色加深
    const bars = voiceEl.querySelectorAll('.voice-bar');
    const activeIndex = Math.floor(progress * bars.length);
    bars.forEach((bar, index) => {
        if (index <= activeIndex) {
            bar.classList.add('played');
        } else {
            bar.classList.remove('played');
        }
    });
    
    // 3. 右侧实时显示当前播放时长 (向上取整显示秒数，最少为1)
    const durationEl = voiceEl.querySelector('.voice-duration');
    if (durationEl) {
        const currentSec = Math.max(1, Math.ceil(currentTime));
        durationEl.innerText = `${currentSec}"`;
    }
}

// 停止所有音频播放
function stopAllAudio() {
    if (globalAudio && !globalAudio.paused) {
        globalAudio.pause();
        globalAudio.currentTime = 0;
    }
    
    // 如果存在动画，停止齿轮
    if (typeof targetGearSpeed !== 'undefined') {
        targetGearSpeed = 0;
    }
    
    document.querySelectorAll('.voice-message').forEach(el => {
        el.classList.remove('playing');
        el.classList.remove('play-singing-anim-infinite'); // 停止播放时移除循环光效
        
        const playIcon = el.querySelector('.play-icon');
        if (playIcon) playIcon.className = 'fas fa-play play-icon';
        
        // 恢复波形颜色和进度线位置
        el.querySelectorAll('.voice-bar').forEach(bar => bar.classList.remove('played'));
        const progressLine = el.querySelector('.voice-progress-line');
        if (progressLine) progressLine.style.left = '0';
        
        // 如果当前是暂停/停止状态，恢复显示总时长
        const durationEl = el.querySelector('.voice-duration');
        if (durationEl && el.dataset.duration) {
            durationEl.innerText = `${el.dataset.duration}"`;
        }
    });

    if (AppState.currentPlayingAudioId) {
        const voiceEl = document.querySelector(`.voice-message[data-id="${AppState.currentPlayingAudioId}"]`);
        if (voiceEl) {
            voiceEl.classList.remove('playing');
            voiceEl.classList.remove('play-singing-anim-infinite');
        }
        AppState.currentPlayingAudioId = null;
    }
}

function handleAudioClick(voiceEl) {
    const url = voiceEl.dataset.audio;
    const id = voiceEl.dataset.id;
    const isPlaying = voiceEl.classList.contains('playing');

    if (isPlaying) {
        stopAllAudio();
    } else {
        stopAllAudio();
        
        // 如果当前音频源不同，才重新赋值，避免重复触发 loadedmetadata
        if (globalAudio.src !== url && !globalAudio.src.includes(url)) {
            globalAudio.src = url;
            
            // 监听 loadedmetadata 事件，获取真实音频时长并更新 UI
            globalAudio.onloadedmetadata = () => {
                const realDuration = Math.ceil(globalAudio.duration);
                voiceEl.dataset.duration = realDuration;
                
                const currentSec = Math.ceil(globalAudio.currentTime) || 1;
                voiceEl.querySelector('.voice-duration').innerText = `${currentSec}"`;
            };
        } else {
            // 如果是同一个音频重新播放，直接重置时间
            globalAudio.currentTime = 0;
            const currentSec = 1;
            voiceEl.querySelector('.voice-duration').innerText = `${currentSec}"`;
        }

        globalAudio.playbackRate = playbackSpeed;
        globalAudio.play().catch(e => console.error("Audio play failed:", e));
        
        voiceEl.classList.add('playing');
        
        // 如果是唱歌类型，播放时添加持续光效
        if (voiceEl.classList.contains('is-singing')) {
            voiceEl.classList.add('play-singing-anim-infinite');
        }

        const playIcon = voiceEl.querySelector('.play-icon');
        if (playIcon) playIcon.className = 'fas fa-pause play-icon';

        // 暂停主页视频
        const mainVideo = document.querySelector('.video-player');
        if (mainVideo && !mainVideo.paused) {
            mainVideo.pause();
            const playOverlay = document.getElementById('playOverlay');
            if (playOverlay) playOverlay.style.opacity = '1';
        }

        AppState.currentPlayingAudioId = id;
    }
}

// ================= 事件委托与交互 =================
commentListDOM.addEventListener('click', (e) => {
    // 1. 点赞
    const likeBtn = e.target.closest('.comment-likes');
    if (likeBtn) {
        const isLiked = likeBtn.classList.contains('liked');
        likeBtn.classList.toggle('liked');
        const icon = likeBtn.querySelector('i');
        const span = likeBtn.querySelector('span');
        icon.className = isLiked ? 'far fa-heart' : 'fas fa-heart';
        let count = parseInt(span.innerText) || 0;
        span.innerText = isLiked ? (count - 1 || '赞') : count + 1;
        return;
    }

    // 2. 回复
    const replyBtn = e.target.closest('.reply-btn');
    if (replyBtn) {
        AppState.replyTo = { id: replyBtn.dataset.id, name: replyBtn.dataset.name };
        document.getElementById('replyingToName').innerText = AppState.replyTo.name;
        document.getElementById('replyingToBar').style.display = 'flex';
        openKeyboard();
        return;
    }

    // 3. 踩功能
    const dislikeBtn = e.target.closest('.comment-dislike');
    if (dislikeBtn) {
        const isDisliked = dislikeBtn.classList.contains('disliked');
        if (isDisliked) {
            dislikeBtn.classList.remove('disliked');
            dislikeBtn.style.fill = 'none';
        } else {
            dislikeBtn.classList.add('disliked');
            dislikeBtn.style.fill = 'currentColor';
        }
        return;
    }
    // 4. 音频播放与拖拽
    const voiceMsg = e.target.closest('.voice-message');
    if (voiceMsg) {
        // 点击倍速按钮
        if (e.target.classList.contains('voice-speed-btn')) {
            e.stopPropagation();
            playbackSpeed = playbackSpeed >= 2 ? 0.5 : playbackSpeed + 0.5;
            e.target.innerText = `${playbackSpeed}x`;
            globalAudio.playbackRate = playbackSpeed;
            return;
        }
        // 如果点击的是波形容器本身，我们认为是拖拽/点击进度，不触发暂停/播放切换
        if (!e.target.closest('.voice-waveform')) {
            handleAudioClick(voiceMsg);
        }
        return;
    }

    // 5. 展开长文本
    const expandBtn = e.target.closest('.expand-text-btn');
    if (expandBtn) {
        const fullText = expandBtn.dataset.full;
        expandBtn.parentElement.innerHTML = fullText;
        return;
    }

    // 6. 展开回复
    const expandRepliesBtn = e.target.closest('.expand-replies');
    if (expandRepliesBtn) {
        if (expandRepliesBtn.dataset.loading) return;
        expandRepliesBtn.dataset.loading = 'true';
        expandRepliesBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> 加载中...';
        setTimeout(() => {
            const parentId = expandRepliesBtn.dataset.parent;
            const shownCount = parseInt(expandRepliesBtn.dataset.shown || "0");
            const parentComment = AppState.comments.find(c => c.id === parentId);
            if (parentComment && parentComment.replies) {
                const container = expandRepliesBtn.parentElement;
                if (!container) return;
                
                // 渲染剩余的回复
                parentComment.replies.slice(shownCount).forEach(r => {
                    const replyDOM = renderCommentItem(r, true, parentComment.id);
                    container.insertBefore(replyDOM, expandRepliesBtn);
                });
                expandRepliesBtn.remove(); // 移除按钮
            }
        }, 500); // 模拟网络延迟
        return;
    }

    // 点击其他区域关闭键盘
    closeKeyboard();
});

// ================= 波形拖拽进度功能 =================
// 监听全局鼠标/触摸事件来实现拖拽
let activeWaveformEl = null;

function handleDragMove(e) {
    if (!isDraggingProgress || !activeWaveformEl) return;
    
    // 支持鼠标或触摸
    const clientX = e.touches ? e.touches[0].clientX : e.clientX;
    const rect = activeWaveformEl.getBoundingClientRect();
    
    // 计算拖拽的相对位置（限制在 0 到 1 之间）
    let progress = (clientX - rect.left) / rect.width;
    progress = Math.max(0, Math.min(1, progress));
    
    const voiceEl = activeWaveformEl.closest('.voice-message');
    const duration = parseFloat(voiceEl.dataset.duration) || 1;
    const previewTime = progress * duration;
    
    // 实时更新UI（但不真正改变音频播放时间，避免卡顿）
    updateVoiceProgressUI(voiceEl, progress, previewTime);
}

function handleDragEnd(e) {
    if (!isDraggingProgress || !activeWaveformEl) return;
    
    const clientX = e.changedTouches ? e.changedTouches[0].clientX : e.clientX;
    const rect = activeWaveformEl.getBoundingClientRect();
    
    let progress = (clientX - rect.left) / rect.width;
    progress = Math.max(0, Math.min(1, progress));
    
    const voiceEl = activeWaveformEl.closest('.voice-message');
    const duration = parseFloat(voiceEl.dataset.duration) || 1;
    const targetTime = progress * duration;
    
    // 如果拖拽的是当前正在播放的音频
    if (AppState.currentPlayingAudioId === voiceEl.dataset.id) {
        globalAudio.currentTime = targetTime;
    } else {
        // 如果拖拽的是没在播放的音频，先设置进度，然后触发播放
        globalAudio.src = voiceEl.dataset.audio;
        globalAudio.currentTime = targetTime;
        handleAudioClick(voiceEl);
    }
    
    // 恢复状态
    voiceEl.classList.remove('dragging');
    isDraggingProgress = false;
    activeWaveformEl = null;
}

// 绑定按下事件到容器
commentListDOM.addEventListener('mousedown', (e) => {
    const waveform = e.target.closest('.voice-waveform');
    if (waveform) {
        isDraggingProgress = true;
        activeWaveformEl = waveform;
        const voiceEl = waveform.closest('.voice-message');
        voiceEl.classList.add('dragging');
        
        // 如果原本就在播放这个，暂停原生 timeupdate 对 UI 的干扰
        handleDragMove(e);
    }
});

commentListDOM.addEventListener('touchstart', (e) => {
    const waveform = e.target.closest('.voice-waveform');
    if (waveform) {
        isDraggingProgress = true;
        activeWaveformEl = waveform;
        const voiceEl = waveform.closest('.voice-message');
        voiceEl.classList.add('dragging');
        handleDragMove(e);
    }
}, { passive: true });

// 全局监听移动和松开事件
document.addEventListener('mousemove', handleDragMove);
document.addEventListener('mouseup', handleDragEnd);

document.addEventListener('touchmove', handleDragMove, { passive: false });
document.addEventListener('touchend', handleDragEnd);

// ================= 输入与回复逻辑 =================
const commentInput = document.getElementById('commentInput');
const sendBtn = document.getElementById('sendBtn');
const cancelReplyBtn = document.getElementById('cancelReplyBtn');

commentInput.addEventListener('input', () => {
    const len = commentInput.value.length;
    if (len > 0) {
        sendBtn.classList.add('active');
    } else {
        sendBtn.classList.remove('active');
    }
});

cancelReplyBtn.addEventListener('click', () => {
    AppState.replyTo = null;
    document.getElementById('replyingToBar').style.display = 'none';
});

sendBtn.addEventListener('click', async () => {
    if (!commentInput.value.trim()) return;
    
    const text = commentInput.value;
    const parentId = AppState.replyTo ? AppState.replyTo.id : null;
    const replyToName = AppState.replyTo ? AppState.replyTo.name : null;
    
    let finalStr = text;
    if (replyToName) {
        finalStr = `回复 @${replyToName} : ${text}`;
    }

    const newCommentData = {
        id: 'c_' + Date.now(),
        userName: '我',
        userAvatar: 'https://api.dicebear.com/7.x/adventurer/svg?seed=Me',
        text: finalStr,
        time: Date.now(),
        location: '本地',
        likes: 0,
        liked: false,
        isAuthorLiked: false,
        parentId: parentId || null
    };

    try {
        if (supabaseClient && !SUPABASE_URL.includes('YOUR_PROJECT_REF')) {
            const { error } = await supabaseClient
                .from('comments')
                .insert([newCommentData]);
            if (error) {
                console.error("Supabase 插入错误:", error);
                throw error;
            }
        }

        const newComment = {
            id: newCommentData.id, 
            user: { name: newCommentData.userName, avatar: newCommentData.userAvatar },
            text: newCommentData.text, 
            time: newCommentData.time, 
            location: newCommentData.location, 
            likes: 0, liked: false, isAuthorLiked: false,
            replies: [], replyCount: 0
        };

        if (parentId) {
            const parentComment = AppState.comments.find(c => c.id === parentId);
            if (parentComment) {
                if (!parentComment.replies) parentComment.replies = [];
                parentComment.replies.unshift(newComment);
                parentComment.replyCount = parentComment.replies.length;
            } else {
                AppState.comments.unshift(newComment);
            }
        } else {
            AppState.comments.unshift(newComment);
        }

        const previousScrollTop = commentListDOM.scrollTop;
        renderList();
        
        commentInput.value = '';
        sendBtn.classList.remove('active');
        closeKeyboard();
        cancelReplyBtn.click();
        
        if (!parentId) {
            commentListDOM.scrollTo({ top: 0, behavior: 'smooth' });
        } else {
            requestAnimationFrame(() => {
                commentListDOM.scrollTo(0, previousScrollTop);
                const newCommentDOM = document.querySelector(`[data-id="${newComment.id}"]`);
                if (newCommentDOM) {
                    const rect = newCommentDOM.getBoundingClientRect();
                    const containerRect = commentListDOM.getBoundingClientRect();
                    if (rect.top < containerRect.top || rect.bottom > containerRect.bottom) {
                        newCommentDOM.scrollIntoView({ behavior: 'smooth', block: 'center' });
                    }
                    newCommentDOM.style.transition = 'background-color 0.5s';
                    newCommentDOM.style.backgroundColor = 'rgba(43, 90, 155, 0.1)';
                    setTimeout(() => {
                        newCommentDOM.style.backgroundColor = 'transparent';
                    }, 1500);
                }
            });
        }
    } catch (e) {
        console.error('Failed to send comment', e);
        alert('发送失败，请稍后重试');
    }
});

// ================= 键盘与基础交互 =================
const commentInputWrapper = document.getElementById('commentInputWrapper');
const expandedToolbar = document.getElementById('expandedToolbar');

function openKeyboard() {
    commentInputWrapper.classList.add('keyboard-open');
    expandedToolbar.style.display = 'flex';
    commentInput.focus();
}

function closeKeyboard() {
    commentInputWrapper.classList.remove('keyboard-open');
    expandedToolbar.style.display = 'none';
    commentInput.blur();
}

document.getElementById('commentInput').addEventListener('click', (e) => {
    e.stopPropagation();
    openKeyboard();
});

document.getElementById('toggleVoiceBtn').addEventListener('click', (e) => {
    e.stopPropagation();
    const voiceCont = document.getElementById('voiceInputContainer');
    const textCont = document.getElementById('textInputContainer');
    if (voiceCont.style.display === 'none') {
        voiceCont.style.display = 'flex';
        textCont.style.display = 'none';
        e.target.className = 'fas fa-keyboard';
    } else {
        voiceCont.style.display = 'none';
        textCont.style.display = 'flex';
        e.target.className = 'fas fa-microphone';
        commentInput.focus();
    }
});

// ================= 发送语音评论逻辑 =================
const voiceInputContainerDOM = document.getElementById('voiceInputContainer'); // 重命名避免和前面冲突
const voiceInputText = document.getElementById('voiceInputText');
const recordingOverlay = document.getElementById('recordingOverlay');
const recordingBox = document.querySelector('.recording-box');
const recordingTimeEl = document.getElementById('recordingTime');
const recordingTipsEl = document.getElementById('recordingTips');

let isRecording = false;
let recordStartTime = 0;
let recordTimer = null;
let startY = 0; // 记录按下的初始Y坐标

let mediaRecorder = null;
let audioChunks = [];

function formatRecordTime(ms) {
    const totalSeconds = Math.floor(ms / 1000);
    const m = Math.floor(totalSeconds / 60);
    const s = totalSeconds % 60;
    return `${m}:${s.toString().padStart(2, '0')}`;
}

function updateRecordingTime() {
    if (!isRecording) return;
    const now = Date.now();
    const duration = now - recordStartTime;
    recordingTimeEl.innerText = formatRecordTime(duration);
}

async function startRecording(e) {
    e.preventDefault(); // 防止触发滚动等默认行为
    if (isRecording) return;
    
    try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        mediaRecorder = new MediaRecorder(stream);
        audioChunks = [];
        
        mediaRecorder.addEventListener("dataavailable", event => {
            audioChunks.push(event.data);
        });

        mediaRecorder.start();

        isRecording = true;
        recordStartTime = Date.now();
        startY = e.touches ? e.touches[0].clientY : e.clientY;
        
        // UI 变化
        voiceInputContainerDOM.classList.add('recording');
        voiceInputText.innerText = '松开 发送';
        recordingOverlay.classList.add('active');
        recordingBox.classList.remove('cancel-state');
        recordingTipsEl.innerText = '松开 发送';
        recordingTimeEl.innerText = '0:00';
        
        // 开启计时器
        recordTimer = setInterval(updateRecordingTime, 100);
    } catch (err) {
        console.error("Microphone access denied or error:", err);
        alert("无法访问麦克风，请检查权限设置");
    }
}

function handleRecordMove(e) {
    if (!isRecording) return;
    e.preventDefault(); // 阻止滚动
    
    const currentY = e.touches ? e.touches[0].clientY : e.clientY;
    const distance = startY - currentY; // 向上滑动的距离
    
    // 如果手指向上滑动超过 50px，进入取消状态
    if (distance > 50) {
        recordingBox.classList.add('cancel-state');
        recordingTipsEl.innerText = '松开 取消发送';
        voiceInputText.innerText = '松开 取消';
    } else {
        recordingBox.classList.remove('cancel-state');
        recordingTipsEl.innerText = '松开 发送';
        voiceInputText.innerText = '松开 发送';
    }
}

function stopRecording(e) {
    if (!isRecording) return;
    
    clearInterval(recordTimer);
    isRecording = false;
    
    // UI 恢复
    voiceInputContainerDOM.classList.remove('recording');
    voiceInputText.innerText = '按住 说话';
    recordingOverlay.classList.remove('active');
    
    const currentY = e.changedTouches ? e.changedTouches[0].clientY : e.clientY;
    const distance = startY - currentY;
    
    // 计算录音总时长（秒）
    const totalSeconds = Math.max(1, Math.floor((Date.now() - recordStartTime) / 1000));
    
    if (mediaRecorder && mediaRecorder.state !== 'inactive') {
        mediaRecorder.addEventListener("stop", () => {
            const audioBlob = new Blob(audioChunks, { type: 'audio/webm' });
            
            // Release microphone
            mediaRecorder.stream.getTracks().forEach(track => track.stop());
            
            if (distance > 50) {
                // 取消发送
                console.log('取消发送语音');
            } else if (totalSeconds < 1) {
                // 录音太短
                alert('说话时间太短');
            } else {
                // 发送语音
                sendVoiceComment(audioBlob, totalSeconds);
            }
        });
        mediaRecorder.stop();
    }
}

async function sendVoiceComment(audioBlob, duration) {
    const parentId = AppState.replyTo ? AppState.replyTo.id : null;
    const fileName = `voice_${Date.now()}.webm`;
    const tempId = 'v_' + Date.now();
    const tempAudioUrl = URL.createObjectURL(audioBlob);
    
    // 1. 乐观 UI 更新：立即构建并插入评论到列表，无需等待模型和网络
    const newComment = {
        id: tempId, 
        user: { name: '我', avatar: 'https://api.dicebear.com/7.x/adventurer/svg?seed=Me' },
        audio: { url: tempAudioUrl, duration: duration, isSinging: false, confidence: 0 },
        time: Date.now(), 
        location: '本地', 
        likes: 0, liked: false, isAuthorLiked: false,
        replies: [], replyCount: 0
    };

    if (parentId) {
        const parentComment = AppState.comments.find(c => c.id === parentId);
        if (parentComment) {
            if (!parentComment.replies) parentComment.replies = [];
            parentComment.replies.unshift(newComment);
            parentComment.replyCount = parentComment.replies.length;
        } else {
            AppState.comments.unshift(newComment);
        }
    } else {
        AppState.comments.unshift(newComment);
    }

    const previousScrollTop = commentListDOM.scrollTop;
    renderList();
    
    closeKeyboard();
    cancelReplyBtn.click();
    
    if (!parentId) {
        commentListDOM.scrollTo({ top: 0, behavior: 'smooth' });
    } else {
        requestAnimationFrame(() => {
            commentListDOM.scrollTo(0, previousScrollTop);
            const newCommentDOM = document.querySelector(`[data-id="${newComment.id}"]`);
            if (newCommentDOM) {
                const rect = newCommentDOM.getBoundingClientRect();
                const containerRect = commentListDOM.getBoundingClientRect();
                if (rect.top < containerRect.top || rect.bottom > containerRect.bottom) {
                    newCommentDOM.scrollIntoView({ behavior: 'smooth', block: 'center' });
                }
            }
        });
    }

    // 2. 异步执行 AI 判定和数据库上传
    try {
        // 并行执行模型推理和上传存储
        const [detectionResult, uploadResult] = await Promise.all([
            detectIsSinging(audioBlob),
            (async () => {
                if (supabaseClient && !SUPABASE_URL.includes('YOUR_PROJECT_REF')) {
                    const { error: uploadError } = await supabaseClient.storage
                        .from('voice_comments')
                        .upload(fileName, audioBlob, { contentType: 'audio/webm' });
                    if (uploadError) throw uploadError;
                    
                    const { data: publicUrlData } = supabaseClient.storage
                        .from('voice_comments')
                        .getPublicUrl(fileName);
                    return publicUrlData.publicUrl;
                }
                return tempAudioUrl;
            })()
        ]);

        const audioUrl = uploadResult;

        // 3. 模型返回结果后，更新本地数据并动态增加动效
        newComment.audio.url = audioUrl;
        newComment.audio.isSinging = detectionResult.isSinging;
        newComment.audio.confidence = detectionResult.confidence;

        if (detectionResult.isSinging) {
            const voiceEl = document.querySelector(`.voice-message[data-id="${tempId}"]`);
            if (voiceEl) {
                // 更新 DOM 上的标志，以确保 handleAudioClick 中能正确识别
                voiceEl.classList.add('is-singing');
                
                // 触发一次性的彩色跑马灯动画
                voiceEl.classList.add('play-singing-anim');
                
                const container = voiceEl.closest('.voice-message-container');
                if (container) {
                    const tagData = getOrGenerateSingerTag(tempId, true);
                    // 预先插入标签，但通过 CSS 设置为透明并向左偏移
                    const tagHTML = `
                        <div class="singing-tag" id="tag-${tempId}">
                            ${tagData.shortText} · 我的声音口袋 <i class="fas fa-chevron-right"></i>
                        </div>
                    `;
                    container.insertAdjacentHTML('beforeend', tagHTML);
                }

                // 动画播放完毕后移除 class，确保之后不再显示光效，并让标签滑动出现
                setTimeout(() => {
                    if (voiceEl) voiceEl.classList.remove('play-singing-anim');
                    
                    // 光效结束后，标签从左到右缓慢滑出
                    const tagEl = document.getElementById(`tag-${tempId}`);
                    if (tagEl) {
                        // 强制重绘以确保 transition 生效
                        void tagEl.offsetWidth;
                        tagEl.classList.add('show');
                    }
                }, 3000); // 与 CSS 中的一次性动画时长 3s 对应
            }
        }

        // 4. 将最终判定结果写入 Supabase 数据库
        if (supabaseClient && !SUPABASE_URL.includes('YOUR_PROJECT_REF')) {
            const newCommentData = {
                id: tempId,
                userName: newComment.user.name,
                userAvatar: newComment.user.avatar,
                text: '',
                audioDuration: duration,
                time: newComment.time,
                location: newComment.location,
                likes: 0,
                liked: false,
                isAuthorLiked: false,
                parentId: parentId || null,
                audioUrl: audioUrl,
                extraData: JSON.stringify({
                    ...detectionResult,
                    tagData: detectionResult.isSinging ? getOrGenerateSingerTag(tempId, true) : null
                })
            };

            const { error: dbError } = await supabaseClient
                .from('comments')
                .insert([newCommentData]);
                
            if (dbError) {
                console.error("Supabase 插入录音数据错误:", dbError);
            }
        }
    } catch (e) {
        console.error('Background task failed for voice comment:', e);
    }
}

// 绑定录音事件
voiceInputContainerDOM.addEventListener('mousedown', startRecording);
voiceInputContainerDOM.addEventListener('touchstart', startRecording, { passive: false });

document.addEventListener('mousemove', handleRecordMove, { passive: false });
document.addEventListener('touchmove', handleRecordMove, { passive: false });

document.addEventListener('mouseup', stopRecording);
document.addEventListener('touchend', stopRecording);

// ================= 无限滚动与初始化 =================
const observer = new IntersectionObserver((entries) => {
    // 已经固定10条数据，不需要无限滚动加载
}, { root: commentListDOM, threshold: 0.1 });

// 视频交互
const video = document.querySelector('.video-player');
const playOverlay = document.getElementById('playOverlay');
video.addEventListener('click', () => {
    if (video.paused) { video.play(); playOverlay.style.opacity = '0'; } 
    else { video.pause(); playOverlay.style.opacity = '1'; }
});

// 面板控制
document.getElementById('openCommentBtn').addEventListener('click', async () => {
    console.log("点击了打开评论区按钮");
    document.getElementById('commentPanel').classList.add('active');
    document.getElementById('mainVideoArea').classList.add('shrunk');
    
    // 隐藏导航栏左侧和中间，保留右侧搜索
    document.getElementById('navLeft').style.opacity = '0';
    document.getElementById('navCenter').style.opacity = '0';
    
    console.log("当前 AppState.comments 长度:", AppState.comments.length);
    // 每次打开或首次打开加载数据
    if (AppState.comments.length === 0) {
        // 显示加载中状态
        commentListDOM.innerHTML = '<div style="text-align:center; padding:40px; color:#999; font-size:14px;"><i class="fas fa-spinner fa-spin" style="margin-right:8px;"></i>评论加载中...</div>';
        
        try {
            console.log("正在尝试 fetchComments...");
            const fetchedComments = await fetchComments();
            console.log("fetchComments 成功返回，结果是:", fetchedComments);
            AppState.comments = fetchedComments || [];
            
            // 初始化时，根据时间对评论进行降序排序（最新的在最上面）
            AppState.comments.sort((a, b) => b.time - a.time);
            
            // 同样对每一条评论的子回复进行时间降序排序
            AppState.comments.forEach(comment => {
                if (comment && comment.replies && comment.replies.length > 0) {
                    comment.replies.sort((a, b) => b.time - a.time);
                }
            });
            
            console.log("排序完成，准备渲染列表...");
            renderList();
            console.log("列表渲染完成");
        } catch (error) {
            console.error("加载评论失败：", error);
            alert("无法连接到数据库，请检查网络或 Supabase 配置");
        }
    } else {
        console.log("已有数据，直接显示，不重新获取");
    }
});

// 页面加载完成后，如果默认就要显示评论，可以自动触发
// document.getElementById('openCommentBtn').click();

// 绑定关闭按钮（现在是父级 div）
document.getElementById('closeCommentBtn').addEventListener('click', () => {
    document.getElementById('commentPanel').classList.remove('active');
    document.getElementById('mainVideoArea').classList.remove('shrunk');
    
    // 恢复导航栏
    document.getElementById('navLeft').style.opacity = '1';
    document.getElementById('navCenter').style.opacity = '1';
    
    closeKeyboard();
    stopAllAudio();
});

// 排序切换功能已删除

// 暴露全局变量用于测试验证
window.AppState = AppState;
window.CommentTestAPI = { renderCommentItem, formatTime, escapeHTML };

// 歌手名单池 (60位)
const SINGER_POOL = [
    "周杰伦", "林俊杰", "陈奕迅", "王力宏", "张学友", "薛之谦", "陶喆", "汪苏泷", "许嵩", "李荣浩",
    "邓紫棋", "张惠妹", "王菲", "孙燕姿", "张靓颖", "林忆莲", "梁静茹", "蔡依林", "莫文蔚", "田馥甄",
    "毛不易", "张杰", "华晨宇", "周深", "李健", "张艺兴", "赵雷", "朴树", "李宗盛", "胡彦斌",
    "五月天", "苏打绿", "张信哲", "周华健", "伍佰", "罗大佑", "费玉清", "齐秦", "王杰", "童安格",
    "那英", "梅艳芳", "刘若英", "李玟", "陈慧娴", "韩红", "张韶涵", "谭维维", "郁可唯", "李宇春",
    "黄家驹", "张国荣", "陈百强", "谭咏麟", "林子祥", "李克勤", "张宇", "郑智化", "卢广仲", "林宥嘉"
];

// 为评论生成并持久化歌手标签数据
function getOrGenerateSingerTag(commentId, isSelf = false) {
    // 如果已经生成过，直接从 AppState 中获取
    if (!AppState.singerTags) {
        AppState.singerTags = {};
    }
    
    if (AppState.singerTags[commentId]) {
        return AppState.singerTags[commentId];
    }
    
    // 随机生成
    const randomSinger = SINGER_POOL[Math.floor(Math.random() * SINGER_POOL.length)];
    const randomPercentage = Math.floor(Math.random() * 50) + 50; // 50 - 99
    const randomThemeKey = THEME_KEYS[Math.floor(Math.random() * THEME_KEYS.length)];
    const theme = THEME_CONFIG[randomThemeKey];
    
    const pocketText = isSelf ? "我的声音口袋" : "Ta的声音口袋";
    const tagData = {
        singer: randomSinger,
        percentage: randomPercentage,
        theme: randomThemeKey, // 保存颜色主题
        displayText: `识别为${randomPercentage}%的${randomSinger} · ${pocketText}`,
        shortText: `识别为${randomPercentage}%的${randomSinger}`, // 移除主题色高亮，使用统一颜色
        pureText: `${randomPercentage}%的${randomSinger}`
    };
    
    AppState.singerTags[commentId] = tagData;
    return tagData;
}

// ================= 全局音频播放器逻辑 =================WebGL Mesh Gradient 背景实现已移除 ================= */

/* ================= 声音口袋页面逻辑 ================= */
const voicePocketPage = document.getElementById('voicePocketPage');

// 绑定标签点击事件（利用事件委托）
document.addEventListener('click', (e) => {
    const tag = e.target.closest('.singing-tag');
    if (tag) {
        // 从标签 ID 中提取评论 ID，例如 "tag-v_12345" -> "v_12345"
        const commentId = tag.id.replace('tag-', '');
        openVoicePocketPage(commentId);
    }
});

// 获取用户的所有唱歌评论（包含子回复）
function getAllSingingCommentsByUser(userName) {
    const results = [];
    const traverse = (comments) => {
        if (!comments || !Array.isArray(comments)) return;
        for (const c of comments) {
            if (c.user && c.user.name === userName && c.audio && c.audio.isSinging) {
                results.push(c);
            }
            if (c.replies && c.replies.length > 0) {
                traverse(c.replies);
            }
        }
    };
    traverse(AppState.comments);
    return results;
}

function openVoicePocketPage(commentId) {
    // 暂停主页视频
    const mainVideo = document.querySelector('.video-player');
    if (mainVideo && !mainVideo.paused) {
        mainVideo.pause();
        const playOverlay = document.getElementById('playOverlay');
        if (playOverlay) playOverlay.style.opacity = '1';
    }

    // 寻找对应的评论数据（可以是从 AppState.comments 或是通过 DOM 查找用户名字）
    let targetComment = null;
    let userName = 'Ta';
    
    const traverse = (comments) => {
        if (!comments || !Array.isArray(comments)) return;
        for (const c of comments) {
            if (c.id === commentId) {
                targetComment = c;
                return;
            }
            if (c.replies) traverse(c.replies);
        }
    };
    traverse(AppState.comments);

    if (targetComment) {
        userName = targetComment.user.name;
    } else if (commentId.startsWith('v_')) {
        userName = '我';
    }
    
    const isSelf = userName === '我';
    
    // 获取该用户所有的歌声片段
    const singingList = getAllSingingCommentsByUser(userName);
    // 如果找不到（例如新发的没在列表里），就把当前的当做唯一一条
    if (singingList.length === 0 && targetComment) {
        singingList.push(targetComment);
    }
    
    let startIndex = singingList.findIndex(c => c.id === commentId);
    if (startIndex === -1) startIndex = 0;

    // 动态生成上方滑动选择器的 items
    const cassetteItemsHTML = singingList.map(c => {
        const isSelf = c.user.name === '我';
        const tData = getOrGenerateSingerTag(c.id, isSelf);
        const theme = THEME_CONFIG[tData.theme] || THEME_CONFIG['blue'];
        
        return `
        <div class="cassette-item" data-id="${c.id}">
            <div class="cassette-placeholder">
                <!-- 底层：背景图 -->
                <div class="cassette-layer layer-bottom" style="background-image: url('${theme.bottomImage}');"></div>
                
                <!-- 中间层：两个齿轮/轴承 div -->
                <div class="cassette-layer layer-middle">
                    <div class="cassette-gear left-gear" style="background-image: url('picture/cd1.png');"></div>
                    <div class="cassette-gear right-gear" style="background-image: url('picture/cd2.png');"></div>
                </div>
                
                <!-- 顶层：预留给未来的外壳 -->
                <div class="cassette-layer layer-top" style="background-image: url('${theme.topImage}');"></div>
            </div>
        </div>
        `;
    }).join('');

    // 渲染页面内容（根据设计图结构）
    voicePocketPage.innerHTML = `
        <div id="react-mesh-gradient-container" style="position: absolute; inset: 0; z-index: -2; overflow: hidden; display: flex; justify-content: center; align-items: center; background: #161823;"></div>
        <div class="pocket-bottom-gradient"></div>

        <div class="pocket-header">
            <i class="fas fa-chevron-left pocket-back-btn" onclick="closeVoicePocketPage()"></i>
            <div class="pocket-title-container">
                <div class="pocket-title"><img src="douyin-2.svg" class="custom-title-icon" alt="music"> 声音口袋</div>
                <div class="pocket-subtitle">用歌声即刻创作</div>
            </div>
        </div>

        <!-- 页面顶部自然光照层 -->
        <div class="pocket-top-ambient-light"></div>

        <!-- 滑动选择器背景光离子动画层 -->
        <div class="particle-container" id="particleContainer"></div>

        <div class="cassette-swiper-container" id="cassetteSwiper">
            <div class="cassette-track" id="cassetteTrack">
                ${cassetteItemsHTML}
            </div>
        </div>

        <div class="bottom-content-wrapper">
            <!-- 下半屏背景图片层 -->
            <div class="pocket-bottom-bg-image" style="background-image: url('picture/image copy.png');"></div>
            
            <div class="voice-info-section">
                <div class="voice-info-left">
                    <h2 id="pocketUserName">${isSelf ? '我' : userName}的歌声</h2>
                    <div class="tag-identified" id="pocketTagName">...</div>
                    <div class="voice-stats">
                        <span class="stat-item"><img src="picture/image copy 3.png" alt="听众" class="stat-icon"> 123720位听众</span>
                        <span class="stat-item"><img src="picture/image copy 2.png" alt="赞" class="stat-icon"> <span id="pocketLikes">0</span></span>
                    </div>
                </div>
                <div class="voice-player-large">
                    <div class="play-btn-large" id="pocketPlayBtn">
                        <i class="fas fa-play"></i>
                    </div>
                    <div class="voice-waveform-large" id="pocketWaveform">
                        <!-- 波形将由 JS 动态生成 -->
                    </div>
                </div>
            </div>

            <div class="creation-panel">
                <div class="creation-panel-bg"></div>
                <div class="panel-header">
                    <div class="panel-title">
                        <h3>用这段歌声即刻创作！</h3>
                        <p>生成定制歌曲图文or视频模版</p>
                    </div>
                    <div class="unlock-count">10w+用户已解锁</div>
                </div>
                
                <div class="template-grid">
                    <div class="template-card t1" onclick="playTemplateVideo('video1.webm')">
                        <div class="likes"> 
                            <div class="title">3d歌词滚动</div>
                            <div class="subtitle">3万人在使用</div>
                        </div>
                    </div>
                    <div class="template-card t2" onclick="playTemplateVideo('video2.webm')">
                        <div class="likes"> 
                            <div class="title">手绘专辑效果</div>
                            <div class="subtitle">3万人在使用</div>
                        </div>
                    </div>
                    <div class="template-card t3">
                        <div class="likes"> 
                            <div class="title">环形歌词动效</div>
                            <div class="subtitle">3万人在使用</div>
                        </div>
                    </div>
                </div>

                <button class="create-btn" onclick="openPhotoPicker()">
                    <img src="shipin-2.svg" class="custom-tool-icon" alt="一键成片" style="filter: invert(1) brightness(0) !important;"> 一键成片
                </button>
            </div>
        </div>
    `;

    // 滑入显示页面
    voicePocketPage.classList.add('active');

    // 渲染 React 版本的流体渐变背景
    // 使用轮询确保 Babel 已经编译并挂载了全局函数
    let retryCount = 0;
    const tryRender = () => {
        if (window.renderReactMeshGradient) {
            // 初始渲染时使用当前选中的卡片颜色
            const initialComment = singingList[startIndex];
            const initialIsSelf = initialComment.user.name === '我';
            const initialTagData = getOrGenerateSingerTag(initialComment.id, initialIsSelf);
            const initialTheme = THEME_CONFIG[initialTagData.theme] || THEME_CONFIG['blue'];
            
            window.renderReactMeshGradient('react-mesh-gradient-container', initialTheme.meshColors);
        } else if (retryCount < 20) {
            retryCount++;
            setTimeout(tryRender, 100);
        }
    };
    tryRender();

    // 初始化粒子动画
    initParticles();

    // 初始化磁带滑动交互
    initCassetteSwiper(singingList, startIndex);
    
    // 初始化声音口袋页内的播放事件
    initPocketWaveformEvents();
    
    document.getElementById('pocketPlayBtn').addEventListener('click', () => {
        if (globalAudio.paused) {
            // 需要重新设置音频并播放，因为如果通过拖拽播放结束了再点播放，需要重置
            if (globalAudio.currentTime >= globalAudio.duration) {
                globalAudio.currentTime = 0;
            }
            globalAudio.play().catch(e => console.error("Pocket Audio play failed:", e));
            document.getElementById('pocketPlayBtn').innerHTML = '<i class="fas fa-pause"></i>';
            targetGearSpeed = MAX_GEAR_SPEED; // 启动齿轮旋转
        } else {
            globalAudio.pause();
            document.getElementById('pocketPlayBtn').innerHTML = '<i class="fas fa-play"></i>';
            targetGearSpeed = 0; // 停止齿轮旋转
        }
    });
}

// 光离子动画实现
let particleInterval;
function initParticles() {
    const container = document.getElementById('particleContainer');
    if (!container) return;
    
    // 清除之前可能存在的定时器
    if (particleInterval) clearInterval(particleInterval);
    container.innerHTML = '';

    const createParticle = () => {
        const particle = document.createElement('div');
        particle.classList.add('particle');
        
        // 随机属性
        const size = Math.random() * 8 + 4; // 增大基础尺寸：4px 到 12px
        const left = Math.random() * 100; // 0% 到 100%
        // 在 60vh 容器内的下半部分（50% - 100% 区域）生成
        const top = Math.random() * 50 + 50; 
        const duration = Math.random() * 4 + 3; // 3s 到 7s 动画时长，飘得更慢更悠闲
        const delay = Math.random() * 3; // 随机延迟
        const flickerDuration = Math.random() * 1.5 + 0.5; // 闪烁周期 0.5s - 2s

        particle.style.width = `${size}px`;
        particle.style.height = `${size}px`;
        particle.style.left = `${left}%`;
        particle.style.top = `${top}%`; // 改为百分比以适应扩大的容器
        particle.style.animationDuration = `${duration}s, ${flickerDuration}s`;
        particle.style.animationDelay = `${delay}s, 0s`;

        container.appendChild(particle);

        // 动画结束后移除 DOM，避免无限堆积
        setTimeout(() => {
            if (particle.parentNode === container) {
                particle.remove();
            }
        }, (duration + delay) * 1000);
    };

    // 初始生成一批
    for (let i = 0; i < 15; i++) {
        createParticle();
    }

    // 持续生成
    particleInterval = setInterval(createParticle, 400);
}

// 磁带滑动逻辑实现
function initCassetteSwiper(singingList, startIndex = 0) {
    const track = document.getElementById('cassetteTrack');
    const items = track.querySelectorAll('.cassette-item');
    if (!track || items.length === 0) return;

    let currentIndex = -1; // 初始为 -1 强制触发更新
    let startX = 0;
    let currentTranslate = 0;
    let isDragging = false;
    let startTranslate = 0;

    // 参数配置
    const itemWidth = 260; // 280px 宽度 + (-20px) margin 抵消后的实际占用宽度
    // 居中偏移量：视口一半减去单个元素一半
    // 为了防止在宽屏浏览器下居中错误，这里获取滑动容器的实际宽度而不是 window.innerWidth
    const containerWidth = document.getElementById('cassetteSwiper').clientWidth;
    const centerOffset = containerWidth / 2 - itemWidth / 2;

    function updatePocketInfo(index) {
        const comment = singingList[index];
        if (!comment) return;

        const isSelf = comment.user.name === '我';
        const tagData = getOrGenerateSingerTag(comment.id, isSelf);

        document.getElementById('pocketUserName').innerText = isSelf ? '我的歌声' : `${comment.user.name}的歌声`;
        
        const pocketTagNameEl = document.getElementById('pocketTagName');
        pocketTagNameEl.innerText = tagData.pureText;
        
        // 应用主题配置
        const theme = THEME_CONFIG[tagData.theme] || THEME_CONFIG['blue'];
        pocketTagNameEl.style.color = theme.tagColor;
        
        // 更新背景动效颜色
        if (window.renderReactMeshGradient) {
            window.renderReactMeshGradient('react-mesh-gradient-container', theme.meshColors);
        }

        document.getElementById('pocketLikes').innerText = comment.likes || 0;

        // 根据时长动态生成波形
        const duration = Math.ceil(comment.audio.duration || 10);
        // 因为容器宽度缩短为 85px，每根柱子+间距约占用 6px，所以固定生成 14 根柱子填满容器
        const barCount = 14;
        let barsHTML = '';
        for (let i = 0; i < barCount; i++) {
            const height = 10 + Math.random() * 20; // 10px 到 30px
            barsHTML += `<div class="bar" style="height: ${height}px"></div>`;
        }
        barsHTML += `<div class="voice-progress-line" id="pocketProgressLine"></div>`;
        // 动态设置宽度，通过内联样式或者计算
        // 假设每根柱子宽 3px，间距 3px，总共 6px
        // 既然 CSS 里写死了宽度，这里就不需要再动态设置 style.width 了，让它自动充满固定宽度的容器
        const pocketWaveform = document.getElementById('pocketWaveform');
        if (pocketWaveform) {
            pocketWaveform.innerHTML = barsHTML;
        }

        // 停止外层列表的音频并播放当前口袋内的音频
        stopAllAudio();
        
        // 使用 setTimeout 确保 UI 渲染完成后再尝试播放
        setTimeout(() => {
            if (globalAudio.src !== comment.audio.url && !globalAudio.src.includes(comment.audio.url)) {
                globalAudio.src = comment.audio.url;
            } else {
                globalAudio.currentTime = 0;
            }
            
            globalAudio.play().catch(e => console.error("Pocket Audio play failed:", e));
            
            const playBtn = document.getElementById('pocketPlayBtn');
            if (playBtn) playBtn.innerHTML = '<i class="fas fa-pause"></i>';
            
            // 自动播放时启动齿轮旋转
            targetGearSpeed = MAX_GEAR_SPEED;
            
            // 如果动画循环还没启动，则启动它
            if (!gearAnimationId) {
                gearAnimationId = requestAnimationFrame(animateGears);
            }
        }, 50);
    }

    // 更新视图状态（缩放、倾斜和透明度）
    function updateView(dragOffset = 0) {
        const totalTranslate = currentTranslate + dragOffset;
        track.style.transform = `translateX(${totalTranslate}px)`;

        items.forEach((item, index) => {
            // 计算当前元素中心点在视口中的绝对 X 坐标
            const itemCenter = totalTranslate + (index * itemWidth) + (itemWidth / 2);
            const viewportCenter = containerWidth / 2;
            
            // 计算元素中心与视口中心的距离差
            const diff = itemCenter - viewportCenter;
            
            // 根据距离差计算缩放和倾斜
            // 距离越远，缩放越小，透明度越低
            const absDiff = Math.abs(diff);
            
            // 外层 div 容器的缩放保持相对稳定，或者只做微调
            // 这里的 scale 主要是控制整个 div 容器（包括间距）的缩放
            const containerScale = Math.max(0.85, 1 - (absDiff / 800)); 
            
            // 调整透明度，中间的完全不透明，两边的半透明
            const opacity = Math.max(0.4, 1 - (absDiff / 400));
            
            // 根据位置决定倾斜方向，符合图片中左侧向左下倾斜，右侧向右下倾斜的扇形排布
            const baseRotate = -10; // 中间基础倾斜角度（左高右低）
            const dynamicRotate = (diff / 25); // 根据距离计算动态倾斜角度
            const rotate = baseRotate + dynamicRotate;
            
            // 垂直方向偏移，模拟圆弧排列，距离中心越远，位置越靠下
            const translateY = Math.abs(diff) / 10;
            
            item.style.transform = `translateY(${translateY}px) scale(${containerScale}) rotate(${rotate}deg)`;
            item.style.opacity = opacity;
            
            // 动态设置层级，让中间的元素覆盖两边的元素
            item.style.zIndex = Math.round(100 - absDiff);
            
            // ====== 核心：针对内部背景图片的动态放大 ======
            // 越靠近中心 (absDiff 越小)，内部图片放大倍数越大
            const placeholder = item.querySelector('.cassette-placeholder');
            if (placeholder) {
                // 使用 transform scale 来放大元素，这样可以真正突破 div 边界
                const bgScale = Math.max(1.45, 2.0 - (absDiff / 500));
                placeholder.style.transform = `scale(${bgScale})`;
                
                // 动态添加弥散光投影 (drop-shadow)
                // 中间的卡片发光最强，边缘的卡片发光减弱
                const shadowOpacity = Math.max(0, 0.4 - (absDiff / 1000));
                // 浅蓝色/青色的光晕，契合原图色调
                placeholder.style.filter = `drop-shadow(0px 15px 30px rgba(120, 200, 220, ${shadowOpacity}))`;
            }
        });
    }

    // 移动到指定的索引
    function snapToIndex(index) {
        const newIndex = Math.max(0, Math.min(index, items.length - 1));
        
        // 如果索引发生了变化，触发信息更新
        if (currentIndex !== newIndex) {
            currentIndex = newIndex;
            updatePocketInfo(currentIndex);
        }
        
        // 计算目标位置，使 currentIndex 对应的元素居中
        currentTranslate = centerOffset - (currentIndex * itemWidth);
        
        // 开启过渡动画
        track.style.transition = 'transform 0.3s cubic-bezier(0.25, 0.46, 0.45, 0.94)';
        items.forEach(item => {
            item.style.transition = 'transform 0.3s cubic-bezier(0.25, 0.46, 0.45, 0.94), opacity 0.3s ease';
        });
        
        updateView(0);
    }

    // 触摸事件监听
    track.addEventListener('touchstart', (e) => {
        isDragging = true;
        startX = e.touches[0].clientX;
        startTranslate = currentTranslate;
        
        // 拖拽时取消过渡动画，实现跟手效果
        track.style.transition = 'none';
        items.forEach(item => {
            item.style.transition = 'none';
        });
    }, { passive: true });

    track.addEventListener('touchmove', (e) => {
        if (!isDragging) return;
        const currentX = e.touches[0].clientX;
        const diffX = currentX - startX;
        
        // 增加阻力效果，如果在两端继续拖拽
        let dragOffset = diffX;
        const maxTranslate = centerOffset;
        const minTranslate = centerOffset - ((items.length - 1) * itemWidth);
        
        if (startTranslate + diffX > maxTranslate) {
            dragOffset = maxTranslate - startTranslate + (diffX * 0.3); // 左侧阻力
        } else if (startTranslate + diffX < minTranslate) {
            dragOffset = minTranslate - startTranslate + (diffX * 0.3); // 右侧阻力
        }

        updateView(dragOffset);
    }, { passive: false });

    track.addEventListener('touchend', (e) => {
        if (!isDragging) return;
        isDragging = false;
        
        const endX = e.changedTouches[0].clientX;
        const diffX = endX - startX;
        
        // 判断滑动方向和距离，决定是否翻页 (阈值设为 50px)
        if (diffX < -50 && currentIndex < items.length - 1) {
            snapToIndex(currentIndex + 1);
        } else if (diffX > 50 && currentIndex > 0) {
            snapToIndex(currentIndex - 1);
        } else {
            // 回弹到当前
            snapToIndex(currentIndex);
        }
    });

    // 鼠标事件兼容 (方便在电脑上调试)
    track.addEventListener('mousedown', (e) => {
        isDragging = true;
        startX = e.clientX;
        startTranslate = currentTranslate;
        track.style.transition = 'none';
        items.forEach(item => item.style.transition = 'none');
    });

    window.addEventListener('mousemove', (e) => {
        if (!isDragging) return;
        const diffX = e.clientX - startX;
        let dragOffset = diffX;
        const maxTranslate = centerOffset;
        const minTranslate = centerOffset - ((items.length - 1) * itemWidth);
        if (startTranslate + diffX > maxTranslate) dragOffset = maxTranslate - startTranslate + (diffX * 0.3);
        else if (startTranslate + diffX < minTranslate) dragOffset = minTranslate - startTranslate + (diffX * 0.3);
        updateView(dragOffset);
    });

    window.addEventListener('mouseup', (e) => {
        if (!isDragging) return;
        isDragging = false;
        const diffX = e.clientX - startX;
        if (diffX < -50 && currentIndex < items.length - 1) snapToIndex(currentIndex + 1);
        else if (diffX > 50 && currentIndex > 0) snapToIndex(currentIndex - 1);
        else snapToIndex(currentIndex);
    });

    // 窗口大小变化时重新计算居中位置
    window.addEventListener('resize', () => {
        snapToIndex(currentIndex);
    });

    // 初始化第一帧
    snapToIndex(startIndex);
}

// ================= 声音口袋播放进度拖拽与齿轮动画逻辑 =================
let isPocketDragging = false;
let gearRotation = 0; // 当前齿轮旋转角度
let gearSpeed = 0; // 当前齿轮旋转速度
let targetGearSpeed = 0; // 目标齿轮旋转速度
const MAX_GEAR_SPEED = -2; // 最大旋转速度 (负数表示逆时针，单位: 度/帧)
let gearAnimationId = null;

// 齿轮动画循环
function animateGears() {
    // 平滑插值速度 (缓动效果: 启动和停止时速度缓慢变化)
    gearSpeed += (targetGearSpeed - gearSpeed) * 0.05;
    
    // 如果速度极小且目标为 0，则完全停止，避免不必要的渲染
    if (Math.abs(gearSpeed) < 0.01 && targetGearSpeed === 0) {
        gearSpeed = 0;
    }
    
    // 如果有速度，更新角度并应用到当前居中的卡片
    if (Math.abs(gearSpeed) > 0) {
        gearRotation += gearSpeed;
        
        // 找到当前正在中间显示的卡片
        const track = document.getElementById('cassetteTrack');
        if (track) {
            // 假设我们通过某种方式知道当前播放的卡片，最简单的是全局应用，因为其他卡片大多被遮挡或模糊
            // 为了精确，我们可以给当前激活的卡片加个类，或者直接选中所有齿轮应用
            const activeGears = track.querySelectorAll('.cassette-gear');
            activeGears.forEach(gear => {
                gear.style.setProperty('--gear-rotation', `${gearRotation}deg`);
            });
        }
    }
    
    gearAnimationId = requestAnimationFrame(animateGears);
}

function initPocketWaveformEvents() {
    const waveform = document.getElementById('pocketWaveform');
    if (!waveform) return;
    
    const handleMove = (e) => {
        if (!isPocketDragging) return;
        const rect = waveform.getBoundingClientRect();
        const clientX = e.touches ? e.touches[0].clientX : e.clientX;
        let progress = (clientX - rect.left) / rect.width;
        progress = Math.max(0, Math.min(1, progress));
        
        const progressLine = document.getElementById('pocketProgressLine');
        if (progressLine) progressLine.style.left = `${progress * 100}%`;
        
        const bars = waveform.querySelectorAll('.bar');
        const activeIndex = Math.floor(progress * bars.length);
        bars.forEach((bar, index) => {
            bar.classList.toggle('played', index <= activeIndex);
        });
    };
    
    const handleEnd = (e) => {
        if (!isPocketDragging) return;
        isPocketDragging = false;
        
        const rect = waveform.getBoundingClientRect();
        const clientX = e.changedTouches ? e.changedTouches[0].clientX : e.clientX;
        let progress = (clientX - rect.left) / rect.width;
        progress = Math.max(0, Math.min(1, progress));
        
        globalAudio.currentTime = progress * (globalAudio.duration || 1);
        
        document.removeEventListener('mousemove', handleMove);
        document.removeEventListener('mouseup', handleEnd);
        document.removeEventListener('touchmove', handleMove);
        document.removeEventListener('touchend', handleEnd);
    };
    
    waveform.addEventListener('mousedown', (e) => {
        isPocketDragging = true;
        document.addEventListener('mousemove', handleMove);
        document.addEventListener('mouseup', handleEnd);
        handleMove(e);
    });
    
    waveform.addEventListener('touchstart', (e) => {
        isPocketDragging = true;
        document.addEventListener('touchmove', handleMove, { passive: false });
        document.addEventListener('touchend', handleEnd);
        handleMove(e);
    }, { passive: true });
}

// 供返回按钮调用的全局函数
window.closeVoicePocketPage = function() {
    const voicePocketPage = document.getElementById('voicePocketPage');
    if (voicePocketPage) {
        voicePocketPage.classList.remove('active');
    }
    // 停止 React 动画渲染以节省性能
    if (window.stopReactMeshGradient) {
        window.stopReactMeshGradient();
    }
    // 停止粒子生成
    if (particleInterval) {
        clearInterval(particleInterval);
    }
    
    // 停止音频播放
    stopAllAudio();
};

// 照片选择器相关逻辑
window.openPhotoPicker = function() {
    const modal = document.getElementById('photoPickerModal');
    if (modal) {
        // 暂停声音口袋的语音播放
        if (globalAudio && !globalAudio.paused) {
            globalAudio.pause();
        }
        
        // 停止齿轮动画
        targetGearSpeed = 0;
        
        // 切换为播放图标
        const playBtn = document.getElementById('pocketPlayBtn');
        if (playBtn) playBtn.innerHTML = '<i class="fas fa-play"></i>';

        // 强制回流触发动画
        modal.style.display = 'flex';
        void modal.offsetWidth;
        modal.classList.add('show');
        
        // 绑定点击事件用于单选逻辑
        const pickerItem = modal.querySelector('.picker-item');
        const confirmBtn = modal.querySelector('.confirm-btn');
        if (pickerItem) {
            pickerItem.onclick = function() {
                this.classList.toggle('selected');
                if (this.classList.contains('selected')) {
                    confirmBtn.classList.add('active');
                } else {
                    confirmBtn.classList.remove('active');
                }
            };
        }
    }
};

window.closePhotoPicker = function() {
    const modal = document.getElementById('photoPickerModal');
    if (modal) {
        modal.classList.remove('show');
        setTimeout(() => {
            // 重置状态
            const pickerItem = modal.querySelector('.picker-item');
            const confirmBtn = modal.querySelector('.confirm-btn');
            if (pickerItem) pickerItem.classList.remove('selected');
            if (confirmBtn) confirmBtn.classList.remove('active');
            modal.style.display = 'none';
        }, 300);
    }
};

let progressInterval = null;
window.startGenerateVideo = function() {
    const confirmBtn = document.querySelector('.confirm-btn');
    if (!confirmBtn.classList.contains('active')) return;
    
    const progressModal = document.getElementById('progressModal');
    const progressText = progressModal.querySelector('.progress-text');
    const progressCircle = progressModal.querySelector('.progress-ring__circle');
    
    // 关闭图片选择器
    window.closePhotoPicker();
    
    // 显示进度条弹窗
    progressModal.style.display = 'flex';
    let progress = 0;
    
    // 重置进度
    progressText.innerText = '0%';
    progressCircle.style.strokeDashoffset = 226;
    
    progressInterval = setInterval(() => {
        progress += Math.floor(Math.random() * 15) + 5;
        if (progress >= 100) {
            progress = 100;
            clearInterval(progressInterval);
            
            // 进度满后，延迟一点跳转到发布编辑页
            setTimeout(() => {
                progressModal.style.display = 'none';
                openEditPublishPage();
            }, 500);
        }
        
        progressText.innerText = `${progress}%`;
        // 计算圆环偏移量 (226 是周长)
        const offset = 226 - (progress / 100) * 226;
        progressCircle.style.strokeDashoffset = offset;
        
    }, 200);
};

window.cancelGenerate = function() {
    if (progressInterval) clearInterval(progressInterval);
    const progressModal = document.getElementById('progressModal');
    if (progressModal) progressModal.style.display = 'none';
};

window.openEditPublishPage = function() {
    const editPage = document.getElementById('editPublishPage');
    if (editPage) {
        editPage.style.display = 'flex';
        // 强制回流触发动画
        void editPage.offsetWidth;
        editPage.classList.add('show');
        
        // 关联当前选中的语音并循环播放
        if (globalAudio && globalAudio.src) {
            globalAudio.loop = true;
            globalAudio.play().catch(e => console.error("Edit page audio play failed:", e));
            
            // 更新顶部的音乐名称
            const musicNameEl = document.getElementById('editMusicName');
            const initialComment = window.singingList ? window.singingList[window.currentIndex] : null;
            if (musicNameEl && initialComment) {
                const displayName = initialComment.user.name === '我' ? '我' : initialComment.user.name;
                musicNameEl.innerText = `@${displayName}创作的原声`;
            }
        }
        
        // 绑定底部卡片的选择逻辑
        const thumbs = editPage.querySelectorAll('.template-thumb');
        const scrollContainer = editPage.querySelector('.template-selector-scroll');
        
        thumbs.forEach(thumb => {
            thumb.onclick = function() {
                // 移除其他激活状态
                thumbs.forEach(t => t.classList.remove('active'));
                // 添加自己的激活状态
                this.classList.add('active');
                
                // 计算并平滑滚动到容器中间
                if (scrollContainer) {
                    const containerCenter = scrollContainer.offsetWidth / 2;
                    const thumbCenter = this.offsetLeft + (this.offsetWidth / 2);
                    const scrollLeft = thumbCenter - containerCenter;
                    
                    scrollContainer.scrollTo({
                        left: scrollLeft,
                        behavior: 'smooth'
                    });
                }
            };
        });

        // 绑定滑动停止后自动吸附到最近的元素
        if (scrollContainer) {
            let isScrolling;
            scrollContainer.addEventListener('scroll', function() {
                // 清除之前的定时器
                window.clearTimeout(isScrolling);
                // 设置一个新的定时器，在滑动停止后触发
                isScrolling = setTimeout(function() {
                    let closestThumb = null;
                    let minDistance = Infinity;
                    const containerCenter = scrollContainer.scrollLeft + scrollContainer.offsetWidth / 2;

                    thumbs.forEach(thumb => {
                        const thumbCenter = thumb.offsetLeft + thumb.offsetWidth / 2;
                        const distance = Math.abs(thumbCenter - containerCenter);
                        if (distance < minDistance) {
                            minDistance = distance;
                            closestThumb = thumb;
                        }
                    });

                    if (closestThumb && !closestThumb.classList.contains('active')) {
                        // 触发点击事件
                        closestThumb.click();
                    }
                }, 150); // 150ms 没滚动认为是停止
            }, false);
        }
    }
};

window.closeEditPublishPage = function() {
    const editPage = document.getElementById('editPublishPage');
    if (editPage) {
        editPage.classList.remove('show');
        setTimeout(() => {
            editPage.style.display = 'none';
            // 停止循环播放并暂停
            if (globalAudio) {
                globalAudio.loop = false;
                globalAudio.pause();
            }
        }, 300);
    }
};

// 模板视频播放逻辑
window.playTemplateVideo = function(videoSrc) {
    const container = document.getElementById('templateVideoContainer');
    const player = document.getElementById('templateVideoPlayer');
    
    if (container && player) {
        // 暂停背景音乐
        if (globalAudio && !globalAudio.paused) {
            globalAudio.pause();
        }
        
        // 停止齿轮动画
        targetGearSpeed = 0;
        
        // 切换为播放图标
        const playBtn = document.getElementById('pocketPlayBtn');
        if (playBtn) playBtn.innerHTML = '<i class="fas fa-play"></i>';
        
        player.src = videoSrc;
        
        // 先设为 display block 但完全透明，并缩小
        container.style.display = 'flex';
        container.classList.remove('show');
        
        // 确保视频取消静音
        player.muted = false;
        
        // 强制回流以触发过渡动画
        void container.offsetWidth;
        
        // 添加 show 类，触发放大和淡入动画
        container.classList.add('show');
        
        player.play().catch(e => console.error("Template video play failed:", e));
        
        // 视频播放结束自动关闭
        player.onended = () => {
            window.closeTemplateVideo();
        };
    }
};

window.closeTemplateVideo = function() {
    const container = document.getElementById('templateVideoContainer');
    const player = document.getElementById('templateVideoPlayer');
    
    if (container && player) {
        player.pause();
        
        // 移除 show 类，触发缩小和淡出动画
        container.classList.remove('show');
        
        // 等待动画结束后彻底隐藏并重置源
        setTimeout(() => {
            player.src = '';
            container.style.display = 'none';
            player.onended = null;
            
            // 恢复声音口袋的音频播放
            if (globalAudio && globalAudio.src) {
                // 如果是从头播放或者需要重置时间可以设置 currentTime = 0
                globalAudio.play().catch(e => console.error("Resume pocket audio failed:", e));
                
                // 恢复播放按钮状态
                const playBtn = document.getElementById('pocketPlayBtn');
                if (playBtn) playBtn.innerHTML = '<i class="fas fa-pause"></i>';
                
                // 恢复齿轮旋转动画
                targetGearSpeed = MAX_GEAR_SPEED;
                if (!gearAnimationId) {
                    gearAnimationId = requestAnimationFrame(animateGears);
                }
            }
        }, 300); // 对应 CSS 中 transition 的 0.3s
    }
};

// 阻止滑动穿透（防止在声音口袋页滑动时触发底层评论区的滚动）
voicePocketPage.addEventListener('touchmove', (e) => {
    e.stopPropagation();
});