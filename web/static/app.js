window.opsResolverApp = function () {
  return {
    ws: null,
    wsReady: false,
    running: false,

    mission: '',
    project: '',
    cluster: '',

    toolCalls: [],
    finalAnswer: '',
    logFile: '',

    _reconnectAttempt: 0,

    get connectionLabel() {
      if (!this.ws) return 'disconnected';
      if (!this.wsReady) return 'connecting';
      return this.running ? 'connected · running' : 'connected';
    },

    get connectionBadgeClass() {
      if (!this.ws) return 'err';
      if (!this.wsReady) return 'warn';
      return 'ok';
    },

    get canRun() {
      return this.wsReady && !this.running && this.mission.trim().length > 0;
    },

    init() {
      this.connect();
    },

    clear() {
      this.toolCalls = [];
      this.finalAnswer = '';
      this.logFile = '';
    },

    connect() {
      const proto = window.location.protocol === 'https:' ? 'wss' : 'ws';
      const url = `${proto}://${window.location.host}/ws`;

      this.wsReady = false;
      this.ws = new WebSocket(url);

      this.ws.addEventListener('open', () => {
        this.wsReady = true;
        this._reconnectAttempt = 0;
      });

      this.ws.addEventListener('close', () => {
        this.wsReady = false;
        this.running = false;
        this.scheduleReconnect();
      });

      this.ws.addEventListener('error', () => {
        this.wsReady = false;
      });

      this.ws.addEventListener('message', (evt) => {
        let msg;
        try {
          msg = JSON.parse(evt.data);
        } catch {
          return;
        }
        this.handleEvent(msg);
      });
    },

    scheduleReconnect() {
      const attempt = Math.min(this._reconnectAttempt + 1, 8);
      this._reconnectAttempt = attempt;
      const delayMs = Math.min(250 * Math.pow(2, attempt), 5000);
      setTimeout(() => this.connect(), delayMs);
    },

    run() {
      if (!this.canRun) return;

      this.clear();
      this.running = true;

      this.ws.send(
        JSON.stringify({
          type: 'run',
          mission: this.mission,
          project: this.project || null,
          cluster: this.cluster || null,
        })
      );
    },

    handleEvent(ev) {
      if (!ev || !ev.type) return;

      if (ev.type === 'status') {
        if (ev.status === 'running') this.running = true;
        if (ev.status === 'idle') this.running = false;
        return;
      }

      if (ev.type === 'tool_start') {
        const argsText = ev.args ? JSON.stringify(ev.args) : '';
        this.toolCalls.push({
          id: ev.id,
          tool: ev.tool,
          args: ev.args || {},
          argsText,
          output: '',
          open: true,
          meta: 'running',
        });
        this.scrollActivityToBottom();
        return;
      }

      if (ev.type === 'tool_output') {
        const t = this.toolCalls.find((x) => x.id === ev.id);
        if (!t) return;
        t.output += ev.chunk || '';
        t.meta = 'running';
        this.scrollActivityToBottom();
        return;
      }

      if (ev.type === 'tool_end') {
        const t = this.toolCalls.find((x) => x.id === ev.id);
        if (!t) return;
        t.meta = ev.ok ? 'done' : 'error';
        t.open = false;
        this.scrollActivityToBottom();
        return;
      }

      if (ev.type === 'final_answer') {
        this.finalAnswer = ev.answer || '';
        this.logFile = ev.log_file || '';
        this.running = false;
        return;
      }

      if (ev.type === 'log') {
        const msg = ev.message || '';
        this.toolCalls.push({
          id: `log-${Date.now()}-${Math.random().toString(16).slice(2)}`,
          tool: 'log',
          args: {},
          argsText: '',
          output: msg,
          open: false,
          meta: 'info',
        });
        this.scrollActivityToBottom();
        return;
      }

      if (ev.type === 'error') {
        this.running = false;
        const msg = ev.error || 'unknown error';
        this.toolCalls.push({
          id: `err-${Date.now()}`,
          tool: 'error',
          args: {},
          argsText: '',
          output: msg,
          open: true,
          meta: 'error',
        });
        this.scrollActivityToBottom();
        return;
      }
    },

    scrollActivityToBottom() {
      this.$nextTick(() => {
        const el = document.getElementById('activity');
        if (el) el.scrollTop = el.scrollHeight;
      });
    },
  };
};
