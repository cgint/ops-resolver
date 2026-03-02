window.opsResolverApp = function () {
  return {
    socket: null,
    wsReady: false,
    running: false,

    mission: '',
    project: '',
    cluster: '',

    darkTheme: true,

    toolCalls: [],
    finalAnswer: '',
    logFile: '',

    capabilities: null,

    markdownConverter: null,

    _reconnectAttempt: 0,

    get connectionLabel() {
      if (!this.socket) return 'disconnected';
      if (!this.wsReady) return 'connecting';
      return this.running ? 'connected · running' : 'connected';
    },

    get connectionBadgeClass() {
      if (!this.socket) return 'err';
      if (!this.wsReady) return 'warn';
      return 'ok';
    },

    get canRun() {
      return this.wsReady && !this.running && this.mission.trim().length > 0;
    },

    init() {
      // Theme initialization
      const savedTheme = localStorage.getItem('theme');
      if (savedTheme === 'light') {
        this.darkTheme = false;
      } else if (savedTheme === 'dark') {
        this.darkTheme = true;
      } else {
        // Default to dark, but could check (window.matchMedia('(prefers-color-scheme: dark)').matches)
        this.darkTheme = true;
      }
      this.applyTheme();

      // Markdown initialization
      if (typeof showdown !== 'undefined') {
        this.markdownConverter = new showdown.Converter({
          tables: true,
          strikethrough: true,
          simplifiedAutoLink: true,
          openLinksInNewWindow: true,
          ghCodeBlocks: true,
        });
      }

      // If the HTML provides default values (value="..." or textarea content),
      // populate the Alpine model from the DOM before we connect.
      const projectEl = this.$el.querySelector('input[x-model="project"]');
      const clusterEl = this.$el.querySelector('input[x-model="cluster"]');
      const missionEl = this.$el.querySelector('textarea[x-model="mission"]');

      if (!this.project && projectEl && projectEl.value) this.project = projectEl.value;
      if (!this.cluster && clusterEl && clusterEl.value) this.cluster = clusterEl.value;
      if (!this.mission && missionEl && missionEl.value) this.mission = missionEl.value;

      this.connect();
    },

    clear() {
      this.toolCalls = [];
      this.finalAnswer = '';
      this.logFile = '';
    },

    toggleTheme() {
      this.darkTheme = !this.darkTheme;
      localStorage.setItem('theme', this.darkTheme ? 'dark' : 'light');
      this.applyTheme();
    },

    applyTheme() {
      if (this.darkTheme) {
        document.documentElement.setAttribute('data-theme', 'dark');
      } else {
        document.documentElement.setAttribute('data-theme', 'light');
      }
    },

    renderMarkdown(text) {
      if (!this.markdownConverter || !text) {
        return text || '';
      }
      return this.markdownConverter.makeHtml(text);
    },

    connect() {
      this.wsReady = false;

      // Socket.IO client from /static/external/socket.io.min.js
      this.socket = io();

      this.socket.on('connect', () => {
        this.wsReady = true;
        this._reconnectAttempt = 0;
        // Request capabilities explicitly to avoid a race with server-side connect emits.
        this.socket.emit('get_capabilities', {});
      });

      this.socket.on('disconnect', () => {
        this.wsReady = false;
        this.running = false;
      });

      // Receive all events (e.g. 'tool_start', 'tool_output', 'final_answer')
      this.socket.onAny((eventName, payload) => {
        this.handleEvent(payload);
      });
    },

    scheduleReconnect() {
      // Socket.IO auto-reconnects; keep method for API compatibility.
    },

    run() {
      if (!this.canRun) return;

      this.clear();
      this.running = true;

      this.socket.emit('run', {
        mission: this.mission,
        project: this.project || null,
        cluster: this.cluster || null,
      });
    },

    handleEvent(ev) {
      if (!ev || !ev.type) return;

      if (ev.type === 'status') {
        if (ev.status === 'running') this.running = true;
        if (ev.status === 'idle') this.running = false;
        return;
      }

      if (ev.type === 'capabilities') {
        this.capabilities = ev;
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
        return;
      }
    },
  };
};
