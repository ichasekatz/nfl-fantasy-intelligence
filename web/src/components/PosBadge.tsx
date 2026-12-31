export default function PosBadge({ pos }: { pos: string }) {
  return (
    <span className={`pos-badge pos-${pos}`}>{pos}</span>
  );
}
