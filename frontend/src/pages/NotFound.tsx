import { Link } from "react-router";
import { Empty } from "../components/ui";

export function NotFound() {
  return (
    <Empty>
      Nothing here.{" "}
      <Link to="/" className="text-accent-ink hover:underline">
        Back to the fleet
      </Link>
    </Empty>
  );
}
