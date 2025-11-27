const feed = document.getElementById('video-feed');
const sysStatus = document.getElementById('sys-status');
const consoleLog = document.getElementById('console-log');
const ammoFill = document.getElementById('ammo-fill');
let timer = null;
let isUserMode = false;

function log(msg) {
    const p = document.createElement('p'); p.textContent = `> ${msg}`; consoleLog.prepend(p);
}

// 1. INIT
document.getElementById('btn-cam').onclick = async () => {
    log("Initializing...");
    const res = await fetch('/start_camera', {method:'POST'});
    if(res.ok) {
        sysStatus.innerText = "ONLINE"; sysStatus.className="status-text online";
        document.getElementById('btn-cam').disabled = true;
        document.getElementById('group-modes').classList.remove('disabled');
        setInterval(async()=>{
            const r = await fetch('/get_camera_frame');
            const d = await r.json();
            if(d.frame) feed.src = 'data:image/jpeg;base64,'+d.frame;
        }, 100);
    }
};

// 2. MODES
document.getElementById('btn-war').onclick = async () => {
    await fetch('/set_warzone', {method:'POST'});
    log("Warzone Active.");
    document.getElementById('group-action').classList.remove('disabled');
};
document.getElementById('btn-face').onclick = async () => {
    const f = document.getElementById('file-face').files[0];
    const fd = new FormData(); fd.append('face_image', f);
    const res = await fetch('/upload_target_face', {method:'POST', body:fd});
    if(res.ok) { log("Face Locked."); document.getElementById('group-action').classList.remove('disabled'); }
};
document.getElementById('btn-user-start').onclick = () => {
    log("Manual Override Engaged.");
    startGame(true);
}

// 3. START GAME
document.getElementById('btn-start').onclick = () => startGame(false);

async function startGame(user) {
    const res = await fetch('/start_game', {
        method:'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({user_mode: user})
    });
    
    if(res.ok) {
        isUserMode = user;
        document.getElementById('btn-start').classList.add('hidden');
        document.getElementById('btn-stop').classList.remove('hidden');
        sysStatus.innerText = user ? "USER CONTROL" : "AI COMBAT";
        sysStatus.style.color = user ? "#0ff" : "red";
        
        timer = setInterval(update, 70);
    }
}

// 4. MOUSE LOGIC
feed.addEventListener('mousemove', (e) => {
    if(!isUserMode) return;
    const rect = feed.getBoundingClientRect();
    const x = (e.clientX - rect.left) / rect.width;
    const y = (e.clientY - rect.top) / rect.height;
    fetch('/update_mouse', {
        method:'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({x:x, y:y})
    });
});

feed.addEventListener('click', async () => {
    if(!isUserMode) return;
    const r = await fetch('/user_shoot', {method:'POST'});
    const d = await r.json();
    if(d.s !== 'skip') {
        log("SHOT FIRED (Training Data Recorded)");
    }
});

// 5. UPDATE LOOP
async function update() {
    const r = await fetch('/get_frame');
    const d = await r.json();
    if(d.frame) {
        feed.src = 'data:image/jpeg;base64,'+d.frame;
        document.getElementById('val-score').innerText = d.score;
        document.getElementById('val-ammo').innerText = d.ammo + "/50";
        document.getElementById('val-eps').innerText = d.epsilon;
        ammoFill.style.width = (d.ammo/50*100) + "%";
        if(d.ammo <= 0) {
            document.getElementById('btn-stop').click();
            alert("MAGAZINE EMPTY");
        }
    }
}

document.getElementById('btn-stop').onclick = async () => {
    await fetch('/stop_game', {method:'POST'});
    clearInterval(timer);
    location.reload();
};