// 简易单元测试框架
function test(name, fn) {
    try {
        fn();
        console.log(`✅ [PASS] ${name}`);
    } catch (e) {
        console.error(`❌ [FAIL] ${name}`);
        console.error(e);
    }
}

function expect(actual) {
    return {
        toBe(expected) {
            if (actual !== expected) {
                throw new Error(`Expected ${expected} but got ${actual}`);
            }
        },
        toContain(expected) {
            if (!actual.includes(expected)) {
                throw new Error(`Expected to contain ${expected} but got ${actual}`);
            }
        }
    };
}

// 延迟执行以确保主脚本已加载
setTimeout(() => {
    console.log("=== 开始执行单元测试 ===");
    
    const { formatTime, escapeHTML } = window.CommentTestAPI;

    test("1. 防XSS过滤测试", () => {
        const input = '<script>alert("xss")</script>';
        const output = escapeHTML(input);
        expect(output).toBe('&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;');
    });

    test("2. 时间格式化测试 - 刚刚", () => {
        const now = Date.now();
        expect(formatTime(now - 10000)).toBe('刚刚');
    });

    test("3. 时间格式化测试 - 分钟前", () => {
        const now = Date.now();
        expect(formatTime(now - 120000)).toBe('2分钟前'); // 2分钟前
    });

    test("4. 评论数据渲染性能测试 (<100ms)", () => {
        const start = performance.now();
        // 生成50条复杂评论数据，仅在本地变量测试，不污染全局状态
        const mockData = [];
        for(let i=0; i<50; i++) {
            mockData.push({
                id: `test_${i}`,
                user: { name: 'Test', avatar: '' },
                text: '测试性能'.repeat(20),
                time: Date.now(),
                likes: 0
            });
        }
        
        // 备份原来的数据
        const backupComments = window.AppState ? window.AppState.comments : [];
        
        if (window.AppState) {
             window.AppState.comments = mockData;
             window.renderList && window.renderList();
             
             // 测完马上恢复真实数据
             window.AppState.comments = backupComments;
             window.renderList && window.renderList();
        }
        
        const end = performance.now();
        const timeTaken = end - start;
        console.log(`   渲染50条数据耗时: ${timeTaken.toFixed(2)}ms`);
        if (timeTaken > 100) throw new Error("渲染时间超过100ms");
    });

    console.log("=== 测试执行完毕 ===");
}, 1000);