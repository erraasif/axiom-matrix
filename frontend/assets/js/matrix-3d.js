/**
 * Axiom Matrix // 3D Radar Sweep Loop Engine
 * Implements clean continuous sweep simulation at target 60FPS
 */

class SpatialRadarSweep {
    constructor(canvasId) {
        this.canvas = document.getElementById(canvasId);
        if (!this.canvas) return;

        this.ctx = this.canvas.getContext('2d');
        this.angle = 0;
        this.nodes = [];
        this.maxNodes = 12;

        this.init();
        this.registerEvents();
        this.generateStaticNodes();
        this.loop();
    }

    init() {
        this.resize();
    }

    registerEvents() {
        window.addEventListener('resize', () => this.resize());
    }

    resize() {
        const rect = this.canvas.parentElement.getBoundingClientRect();
        this.canvas.width = rect.width;
        this.canvas.height = rect.height;
        this.centerX = this.canvas.width / 2;
        this.centerY = this.canvas.height / 2;
        // Radial radius constrained within bounding margins
        this.radius = Math.min(this.centerX, this.centerY) * 0.85;
    }

    generateStaticNodes() {
        this.nodes = [];
        for (let i = 0; i < this.maxNodes; i++) {
            const distanceFactor = 0.2 + Math.random() * 0.75;
            const nodeAngle = Math.random() * Math.PI * 2;
            this.nodes.push({
                x: Math.cos(nodeAngle) * (this.radius * distanceFactor),
                y: Math.sin(nodeAngle) * (this.radius * distanceFactor),
                intensity: Math.random() * 0.8 + 0.2,
                id: `node-${Math.floor(Math.random() * 9000 + 1000)}`
            });
        }
    }

    drawRadarBackground() {
        const isLightMode = document.body.classList.contains('light-override');
        const strokeColor = isLightMode ? 'rgba(15, 23, 42, 0.12)' : 'rgba(255, 62, 108, 0.15)';
        const tickColor = isLightMode ? 'rgba(15, 23, 42, 0.2)' : 'rgba(255, 62, 108, 0.3)';

        this.ctx.strokeStyle = strokeColor;
        this.ctx.lineWidth = 1;

        // Render Concentric Structural Circles
        for (let r = this.radius / 4; r <= this.radius; r += this.radius / 4) {
            this.ctx.beginPath();
            this.ctx.arc(this.centerX, this.centerY, r, 0, Math.PI * 2);
            this.ctx.stroke();
        }

        // Render Axis Indicators
        this.ctx.beginPath();
        this.ctx.moveTo(this.centerX - this.radius, this.centerY);
        this.ctx.lineTo(this.centerX + this.radius, this.centerY);
        this.ctx.moveTo(this.centerX, this.centerY - this.radius);
        this.ctx.lineTo(this.centerX, this.centerY + this.radius);
        this.ctx.stroke();

        // Render Tick markings on borders
        this.ctx.fillStyle = tickColor;
        this.ctx.font = '8px monospace';
        this.ctx.fillText("R_AXIS 01", this.centerX + 5, this.centerY - this.radius + 15);
        this.ctx.fillText("R_AXIS 02", this.centerX + this.radius - 50, this.centerY - 5);
    }

    drawSweepLine() {
        const isLightMode = document.body.classList.contains('light-override');
        const startColor = isLightMode ? 'rgba(208, 28, 75, 0.4)' : 'rgba(255, 62, 108, 0.6)';
        const endColor = 'rgba(0, 0, 0, 0)';

        this.ctx.save();
        this.ctx.translate(this.centerX, this.centerY);
        this.ctx.rotate(this.angle);

        // Draw sweeping sector gradient
        const sweepGradient = this.ctx.createRadialGradient(0, 0, 0, 0, 0, this.radius);
        sweepGradient.addColorStop(0, startColor);
        sweepGradient.addColorStop(1, endColor);

        this.ctx.fillStyle = sweepGradient;
        this.ctx.beginPath();
        this.ctx.moveTo(0, 0);
        // Draw the sweeping wedge arc (approx 35 degrees sweep trail width)
        this.ctx.arc(0, 0, this.radius, -0.6, 0);
        this.ctx.closePath();
        this.ctx.fill();

        // High intensity sweeping beam line
        this.ctx.strokeStyle = isLightMode ? '#D01C4B' : '#FF3E6C';
        this.ctx.lineWidth = 1.5;
        this.ctx.beginPath();
        this.ctx.moveTo(0, 0);
        this.ctx.lineTo(this.radius, 0);
        this.ctx.stroke();

        this.ctx.restore();
    }

    drawTargetNodes() {
        const isLightMode = document.body.classList.contains('light-override');
        this.nodes.forEach(node => {
            // Check position delta to check intersection with sweep line
            const nodeAngleRaw = Math.atan2(node.y, node.x);
            const nodeAngle = nodeAngleRaw < 0 ? nodeAngleRaw + Math.PI * 2 : nodeAngleRaw;
            
            // Normalize current rotation angle to [0, 2PI] range
            const normalizedSweepAngle = this.angle % (Math.PI * 2);
            const angleDiff = Math.abs(normalizedSweepAngle - nodeAngle);

            let nodeActive = false;
            // Highlight nodes within range sweep width
            if (angleDiff < 0.25 || (Math.PI * 2 - angleDiff) < 0.25) {
                nodeActive = true;
                node.intensity = 1.0;
            } else {
                // Natural decay representation over time
                node.intensity = Math.max(0.15, node.intensity - 0.005);
            }

            const visualX = this.centerX + node.x;
            const visualY = this.centerY + node.y;

            // Render node target point
            const baseColor = isLightMode ? 'rgba(208, 28, 75,' : 'rgba(255, 62, 108,';
            this.ctx.fillStyle = `${baseColor} ${node.intensity})`;
            this.ctx.beginPath();
            this.ctx.arc(visualX, visualY, nodeActive ? 5 : 3, 0, Math.PI * 2);
            this.ctx.fill();

            // Label text drawing on highlighted vector items
            if (nodeActive) {
                this.ctx.strokeStyle = isLightMode ? 'rgba(15, 23, 42, 0.4)' : 'rgba(255, 62, 108, 0.4)';
                this.ctx.lineWidth = 0.5;
                this.ctx.beginPath();
                this.ctx.moveTo(visualX, visualY);
                this.ctx.lineTo(visualX + 15, visualY - 15);
                this.ctx.stroke();

                this.ctx.fillStyle = isLightMode ? '#0F172A' : '#FFFFFF';
                this.ctx.font = '7px monospace';
                this.ctx.fillText(node.id, visualX + 18, visualY - 12);
            }
        });
    }

    loop() {
        // Locked 60FPS loop via requestAnimationFrame
        this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);

        this.drawRadarBackground();
        this.drawTargetNodes();
        this.drawSweepLine();

        // Increment rotation matrix angles (approx 2 units speed)
        this.angle += 0.015;
        if (this.angle > Math.PI * 2) {
            this.angle = 0;
        }

        requestAnimationFrame(() => this.loop());
    }
}

// Initializer Hook when micro-frontend window loads
document.addEventListener('DOMContentLoaded', () => {
    new SpatialRadarSweep('radar-canvas');
});