/* Drawing a mask over an image field. The mask has the size of the image. */

const make = (tag, properties) => Object.assign(document.createElement(tag), properties);

/** field: from setupImageField(). tools: an empty box for the buttons. brush: the number field with the size in pixels of the image. */
export function setupMask(field, tools, brush) {
    const canvas = make("canvas", {className: "mask", hidden: true}), cursor = make("div", {className: "brush", hidden: true});
    const undo = make("button", {type: "button", textContent: "↩ Undo"}), clear = make("button", {type: "button", textContent: "Clear mask"});
    const draw = canvas.getContext("2d");
    let strokes = [], current = null, active = false;
    field.box.append(canvas, cursor);
    tools.append(undo, clear);

    /** The image is centered in the canvas element: object-fit: contain. */
    function geometry() {
        const box = canvas.getBoundingClientRect(), scale = Math.min(box.width / canvas.width, box.height / canvas.height);
        return {box, scale, left: box.left + (box.width - canvas.width * scale) / 2, top: box.top + (box.height - canvas.height * scale) / 2};
    }
    function point(event) {
        const {scale, left, top} = geometry();
        return [(event.clientX - left) / scale, (event.clientY - top) / scale];
    }
    function paint(target, stroke) {
        Object.assign(target, {strokeStyle: "#fff", lineWidth: stroke.size, lineCap: "round", lineJoin: "round"});
        target.beginPath();
        target.moveTo(...stroke.points[0]);
        for (const place of stroke.points) target.lineTo(...place); // a single point becomes a dot
        target.stroke();
    }
    function show() {
        canvas.hidden = !active || !field.value;
        cursor.hidden = true;
        undo.disabled = clear.disabled = !strokes.length;
        draw.clearRect(0, 0, canvas.width, canvas.height);
        strokes.forEach(stroke => paint(draw, stroke));
    }
    function moveCursor(event) {
        const {scale} = geometry(), parent = field.box.getBoundingClientRect(), size = Number(brush.value) * scale;
        cursor.hidden = false;
        cursor.style.cssText = `width: ${size}px; height: ${size}px; left: ${event.clientX - parent.left - size / 2}px; top: ${event.clientY - parent.top - size / 2}px`;
    }

    canvas.addEventListener("pointerdown", event => {
        if (event.button) return;
        event.preventDefault();
        canvas.setPointerCapture(event.pointerId);
        current = {size: Math.max(Number(brush.value), 1), points: [point(event)]};
        strokes.push(current);
        show();
        moveCursor(event);
    });
    canvas.addEventListener("pointermove", event => {
        moveCursor(event);
        if (!current) return;
        for (const part of event.getCoalescedEvents?.() ?? [event]) current.points.push(point(part));
        show();
        moveCursor(event);
    });
    for (const name of ["pointerup", "pointercancel"]) canvas.addEventListener(name, () => { current = null; });
    canvas.addEventListener("pointerleave", () => { cursor.hidden = true; });
    undo.addEventListener("click", () => {
        strokes.pop();
        show();
    });
    clear.addEventListener("click", () => {
        strokes = [];
        show();
    });

    return {
        /** After the image changed. */
        reset() {
            strokes = [];
            canvas.width = field.image.naturalWidth || 1;
            canvas.height = field.image.naturalHeight || 1;
            show();
        },
        setActive(value) {
            active = value;
            show();
        },
        get empty() { return !strokes.length; },
        /** White on black, as a data URL. */
        read() {
            const result = make("canvas", {width: canvas.width, height: canvas.height}), target = result.getContext("2d");
            target.fillRect(0, 0, result.width, result.height);
            strokes.forEach(stroke => paint(target, stroke));
            return result.toDataURL("image/png");
        },
    };
}
