import base64
import json
import os
import urllib.parse
import urllib.request

def run_workflow(api_key, workspace, workflow, image_path):
    """Run Roboflow workflow and return parsed JSON response."""
    if not os.path.exists(image_path):
        print(f"Error: image not found: {image_path}")
        return None

    print(f"Analyzing image: {image_path}")

    with open(image_path, "rb") as f:
        image_data = f.read()

    image_b64 = base64.b64encode(image_data).decode("utf-8")

    url = f"https://detect.roboflow.com/infer/workflows/{workspace}/{workflow}"
    params = {"api_key": api_key}
    full_url = f"{url}?{urllib.parse.urlencode(params)}"

    payload = {
        "api_key": api_key,
        "inputs": {
            "image": {
                "type": "base64",
                "value": image_b64,
            }
        },
    }

    request = urllib.request.Request(
        full_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            print("Detection complete")
            return json.loads(response.read().decode("utf-8"))
    except Exception as exc:
        print(f"Workflow error: {exc}")
        return None


def _as_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def extract_detections(result):
    """Extract predictions from multiple possible workflow output formats."""
    def _extract_predictions(node):
        if isinstance(node, list):
            return [p for p in node if isinstance(p, dict)]
        if isinstance(node, dict):
            predictions = node.get("predictions")
            if isinstance(predictions, list):
                return [p for p in predictions if isinstance(p, dict)]
        return []

    def _extract_from_output_item(output_item):
        if not isinstance(output_item, dict):
            return []

        # Prefer detector boxes from workflow object-detection blocks.
        detection_predictions = _extract_predictions(output_item.get("detection_predictions"))
        if detection_predictions:
            return detection_predictions

        # Fallback for workflows that expose predictions directly.
        direct_predictions = _extract_predictions(output_item.get("predictions"))
        if direct_predictions:
            return direct_predictions

        # Final fallback for nested predictions container formats.
        predictions_block = output_item.get("predictions")
        if isinstance(predictions_block, dict):
            nested_predictions = _extract_predictions(predictions_block)
            if nested_predictions:
                return nested_predictions

        return []

    if not isinstance(result, dict):
        return []

    outputs = result.get("outputs")

    if isinstance(outputs, list):
        detections = []
        for output_item in outputs:
            detections.extend(_extract_from_output_item(output_item))
        return detections

    if isinstance(outputs, dict):
        detections = []
        for output_item in outputs.values():
            detections.extend(_extract_from_output_item(output_item))
        return detections

    return []


def save_annotated_image(image_path, detections, output_path):
    """
    Save the original image with bounding boxes drawn over detected disease areas.
    Requires Pillow (`pip install pillow`).
    """
    
    from PIL import Image, ImageDraw, ImageFont
    

    with Image.open(image_path) as source_img:
        image = source_img.convert("RGB")

    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    line_width = max(2, int(min(image.size) * 0.01))

    colors = {
        "healthy": "#00AA00",
        "diseased": "#CC0000",
        "blight": "#FF6600",
        "rust": "#CC6600",
        "spot": "#E6A700",
    }

    for det in detections:
        x = _as_float(det.get("x", 0.0))
        y = _as_float(det.get("y", 0.0))
        width = _as_float(det.get("width", 0.0))
        height = _as_float(det.get("height", 0.0))

        left = max(0, x - width / 2)
        top = max(0, y - height / 2)
        right = min(image.width - 1, x + width / 2)
        bottom = min(image.height - 1, y + height / 2)

        disease = str(det.get("class", "suspected-disease"))
        confidence = _as_float(det.get("confidence", 0.0))
        color = colors.get(disease.lower(), "#CC0000")

        draw.rectangle([(left, top), (right, bottom)], outline=color, width=line_width)

        label = f"{disease} {confidence:.1%}"
        text_box = draw.textbbox((0, 0), label, font=font)
        text_w = text_box[2] - text_box[0]
        text_h = text_box[3] - text_box[1]

        label_x = left
        label_y = max(0, top - text_h - 6)
        draw.rectangle(
            [(label_x, label_y), (label_x + text_w + 8, label_y + text_h + 4)],
            fill=color,
        )
        draw.text((label_x + 4, label_y + 2), label, fill="white", font=font)

    image.save(output_path)
    print(f"Annotated image saved: {output_path}")
    return True


def main():
    # Configuration
    api_key = "OJYj1ZBuZj0xRueZqG51"
    workspace = "plant-vision-system"
    workflow = "detect-and-classify-2"
    image_path = "Diseased Leaf.webp"
    output_image = "disease_detection_boxed.png"

    print("=" * 70)
    print("PLANT DISEASE DETECTION")
    print("=" * 70)
    print(f"Input image:  {image_path}")
    print(f"Output image: {output_image}")
    print("=" * 70)
    
    result = run_workflow(api_key, workspace, workflow, image_path)
    if not result:
        return

    detections = extract_detections(result)
    if not detections:
        print("No diseased areas detected.")
        return

    print(f"Found {len(detections)} disease(s):")
    for idx, det in enumerate(detections, start=1):
        disease = det.get("class", "unknown")
        confidence = _as_float(det.get("confidence", 0.0))
        print(f"  {idx}. There is a {confidence:.1%} chance this plant has {disease}")

    save_annotated_image(image_path, detections, output_image)

    
if __name__ == "__main__":
    main()
